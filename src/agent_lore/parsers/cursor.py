from __future__ import annotations

import hashlib
import json
import re
import shutil
import sqlite3
import tempfile
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from agent_lore.parsers.model import ParseResult, ToolCall, Turn, key_arg, tool_class

_LIMIT = 4000
_REASONING = {"reasoning", "redacted-reasoning"}
_INJECTED = (
    "<user_info>",
    "<rules>",
    "<system-reminder>",
    "<system_reminder>",
    "<system_notification>",
    "<manually_attached_skills>",
    "Your conversation was summarized",
)
_ROLES = {"user", "assistant", "tool", "system"}
_WS = re.compile(r"(?m)^Workspace Path:\s*(.+?)\s*$")


def _trim(text: str) -> str:
    return text[:_LIMIT]


def _varint(buf: bytes, index: int) -> tuple[int, int]:
    value = 0
    shift = 0
    while index < len(buf) and shift <= 63:
        byte = buf[index]
        index += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, index
        shift += 7
    raise ValueError("bad varint")


def _child_ids(buf: bytes) -> list[str]:
    """32-byte field-1 digests, in the order the tree stores them."""
    index = 0
    kids: list[str] = []
    while index < len(buf):
        key, index = _varint(buf, index)
        field, wire = key >> 3, key & 7
        if wire == 0:
            _, index = _varint(buf, index)
        elif wire == 1:
            if index + 8 > len(buf):
                raise ValueError("truncated")
            index += 8
        elif wire == 5:
            if index + 4 > len(buf):
                raise ValueError("truncated")
            index += 4
        elif wire == 2:
            length, index = _varint(buf, index)
            if length < 0 or index + length > len(buf):
                raise ValueError("truncated")
            chunk = buf[index:index + length]
            index += length
            if field == 1 and length == 32:
                kids.append(chunk.hex())
        else:
            raise ValueError("bad wire")
    return kids


def _root_ms(buf: bytes) -> int | None:
    """Epoch-ms snapshot time a tree root stores in top-level varint field 26, if any."""
    index = 0
    try:
        while index < len(buf):
            key, index = _varint(buf, index)
            field, wire = key >> 3, key & 7
            if wire == 0:
                value, index = _varint(buf, index)
                if field == 26:
                    return value
            elif wire == 1:
                index += 8
            elif wire == 5:
                index += 4
            elif wire == 2:
                length, index = _varint(buf, index)
                index += length
            else:
                return None
    except ValueError:
        return None
    return None


def _identity(message: dict) -> str:
    """Key that survives Cursor re-saving a message: reasoning parts and providerOptions are dropped."""
    content = message.get("content")
    if isinstance(content, list):
        content = [
            {k: v for k, v in part.items() if k != "providerOptions"} if isinstance(part, dict) else part
            for part in content
            if not (isinstance(part, dict) and part.get("type") in _REASONING)
        ]
    body = [message.get("role"), message.get("id"), content]
    return "msg:" + hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _as_message(data: bytes) -> dict | None:
    if not data or data[:1] not in (b"{", b"["):
        return None
    try:
        obj = json.loads(data)
    except json.JSONDecodeError:
        return None
    if isinstance(obj, dict) and obj.get("role") in _ROLES and "content" in obj:
        return obj
    return None


def _plain(content: object) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for part in content:
        if isinstance(part, str):
            parts.append(part)
        elif isinstance(part, dict) and isinstance(part.get("text"), str):
            parts.append(part["text"])
    return "\n".join(parts)


def _classify_user(text: str) -> tuple[str, str]:
    stripped = text.lstrip()
    if stripped.startswith(_INJECTED) or "<system_notification>" in text:
        return text.strip(), "injected"
    if "<user_query>" in text:
        start = text.find("<user_query>") + len("<user_query>")
        end = text.find("</user_query>", start)
        inner = text[start:] if end < 0 else text[start:end]
        return inner.strip(), "human"
    if stripped.startswith("<timestamp"):
        return text.strip(), "injected"
    return text.strip(), "human"


def _ms(value: object) -> str | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        moment = datetime.fromtimestamp(float(value) / 1000.0, timezone.utc)
    except (OverflowError, OSError, ValueError):
        return None
    if moment.microsecond:
        return moment.strftime("%Y-%m-%dT%H:%M:%S.") + f"{moment.microsecond // 1000:03d}Z"
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _tool_error(part: dict, text: str) -> bool:
    if part.get("is_error") is True or part.get("isError") is True:
        return True
    status = part.get("status")
    if isinstance(status, str) and status.lower() in {"error", "failed"}:
        return True
    return text.lstrip().startswith("Error running tool:")


def _noted_failure(message: dict) -> bool:
    """Cursor notes a tool's outcome beside the message: `isError`, or a `failure` or `error` instead of `success`."""
    options = message.get("providerOptions")
    cursor = options.get("cursor") if isinstance(options, dict) else None
    note = cursor.get("highLevelToolCallResult") if isinstance(cursor, dict) else None
    if not isinstance(note, dict):
        return False
    output = note.get("output")
    return note.get("isError") is True or (isinstance(output, dict) and ("failure" in output or "error" in output))


def _result_text(value: object) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    return json.dumps(value, ensure_ascii=False)


def _args(value: object) -> tuple[dict, str]:
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}, value
        if isinstance(parsed, dict):
            return parsed, value
        return {}, value
    if isinstance(value, dict):
        return value, json.dumps(value, ensure_ascii=False)
    if value is None:
        return {}, ""
    return {}, json.dumps(value, ensure_ascii=False)


def _load(path: Path) -> tuple[dict, dict[str, bytes]]:
    """Copy the store (and its WAL) and read that copy. The original is never opened."""
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "store.db"
        shutil.copy2(path, dest)
        for suffix in ("-wal", "-shm"):
            side = path.with_name(path.name + suffix)
            if side.is_file():
                shutil.copy2(side, dest.with_name(dest.name + suffix))
        con = sqlite3.connect(dest)
        try:
            row = con.execute("SELECT value FROM meta WHERE key = '0'").fetchone()
            blobs: dict[str, bytes] = {}
            for bid, data in con.execute("SELECT id, data FROM blobs"):
                blobs[str(bid)] = bytes(data or b"")
        finally:
            con.close()
    if row is None or not isinstance(row[0], str) or not row[0]:
        return {}, blobs
    raw = row[0].strip()
    try:
        if raw[:1] in "{[":
            meta = json.loads(raw)
        else:
            meta = json.loads(bytes.fromhex(raw))
    except (json.JSONDecodeError, ValueError):
        return {}, blobs
    return (meta if isinstance(meta, dict) else {}), blobs


def _never_sent(path: Path, blobs: dict[str, bytes]) -> bool:
    """A chat opened and never sent has no tree: Cursor says so in meta.json, and no reply was saved."""
    try:
        noted = json.loads(path.with_name("meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(noted, dict) or noted.get("hasConversation") is not False:
        return False
    return not any((_as_message(data) or {}).get("role") in {"assistant", "tool"} for data in blobs.values())


def parse_cursor(path: Path, find_root: Callable[[str], str | None] | None = None) -> ParseResult:
    """`find_root(agent id)` is for a store that does not record its own newest tree (Cursor's SDK agents)."""
    session_fallback = path.parent.name
    try:
        meta, blobs = _load(path)
    except Exception:
        return ParseResult(
            session_id=session_fallback,
            agent="cursor",
            cwd=None,
            git_branch=None,
            started_at=None,
            ended_at=None,
            turns=[],
            tool_calls=[],
            bad_lines=1,
        )

    agent_id = meta.get("agentId")
    session_id = agent_id if isinstance(agent_id, str) and agent_id else session_fallback
    started = _ms(meta.get("createdAt"))
    subagent = isinstance(meta.get("subagentInfo"), dict)
    model = meta.get("lastUsedModel") if isinstance(meta.get("lastUsedModel"), str) else None

    turns: list[Turn] = []
    calls: list[ToolCall] = []
    by_id: dict[str, ToolCall] = {}
    cwd: str | None = None
    bad_lines = 0
    call_seq = 0
    ended: str | None = None

    stamp: str | None = None  # snapshot time of the root being walked

    def add_turn(role: str, text: str, raw: str, reasoning: str | None, user_kind: str | None) -> Turn:
        turn = Turn(
            seq=len(turns),
            native_id=None,
            ts=stamp,
            role=role,
            text=_trim(text),
            reasoning=_trim(reasoning) if reasoning else None,
            is_subagent=subagent,
            model=model if role == "assistant" else None,
            raw_json=raw,
            user_kind=user_kind,
        )
        turns.append(turn)
        return turn

    def emit(obj: dict, data: bytes) -> None:
        nonlocal cwd, call_seq
        role = obj.get("role") if isinstance(obj.get("role"), str) else "system"
        content = obj.get("content")
        raw = data.decode("utf-8", "replace")
        if role == "user":
            original = _plain(content)
            if cwd is None:
                match = _WS.search(original)
                if match:
                    cwd = match.group(1).strip()
            text, kind = _classify_user(original)
            add_turn("user", text, raw, None, kind)
            return
        if role == "assistant":
            texts: list[str] = []
            thoughts: list[str] = []
            uses: list[dict] = []
            if isinstance(content, str):
                texts.append(content)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, str):
                        texts.append(part)
                        continue
                    if not isinstance(part, dict):
                        continue
                    ptype = part.get("type")
                    if ptype == "text" and isinstance(part.get("text"), str):
                        texts.append(part["text"])
                    elif ptype == "reasoning" and isinstance(part.get("text"), str) and part["text"]:
                        thoughts.append(part["text"])
                    elif ptype == "tool-call":
                        uses.append(part)
            turn = add_turn("assistant", "\n".join(texts), raw, "\n".join(thoughts) if thoughts else None, None)
            for part in uses:
                name = part.get("toolName") if isinstance(part.get("toolName"), str) else ""
                if not name and isinstance(part.get("name"), str):
                    name = part["name"]
                inp, input_json = _args(part.get("args") if "args" in part else part.get("input"))
                origin = part.get("toolCallId") if isinstance(part.get("toolCallId"), str) and part.get("toolCallId") else ""
                if not origin and isinstance(part.get("id"), str):
                    origin = part["id"]
                if not origin:
                    origin = f"missing-{call_seq}"
                cid = origin if origin not in by_id else f"{origin}~{call_seq}"
                call = ToolCall(
                    call_id=cid,
                    turn_seq=turn.seq,
                    seq=call_seq,
                    tool_name=name,
                    tool_class=tool_class(name),
                    key_arg=key_arg(name, inp),
                    input_json=input_json,
                )
                call_seq += 1
                calls.append(call)
                by_id[cid] = call
                if origin not in by_id:
                    by_id[origin] = call
            return
        if role == "tool":
            parts = content if isinstance(content, list) else []
            for part in parts:
                if not isinstance(part, dict) or part.get("type") != "tool-result":
                    continue
                text = _result_text(part.get("result"))
                cid = part.get("toolCallId") if isinstance(part.get("toolCallId"), str) else None
                call = by_id.get(cid) if cid else None
                if call is None:
                    continue
                trimmed = _trim(text)
                call.result_text = trimmed
                if _tool_error(part, text) or _noted_failure(obj):
                    call.is_error = True
                    call.error_text = trimmed
            return
        add_turn("system", _plain(content), raw, None, None)

    def walk(blob_id: object, seen: set[str]) -> None:
        nonlocal bad_lines
        if not isinstance(blob_id, str) or not blob_id or blob_id in seen:
            if not isinstance(blob_id, str) or not blob_id:
                bad_lines += 1
            return
        seen.add(blob_id)
        data = blobs.get(blob_id)
        if data is None:
            bad_lines += 1
            return
        message = _as_message(data)
        if message is not None:
            key = _identity(message)
            if key in seen:
                return
            seen.add(key)
            emit(message, data)
            return
        try:
            kids = _child_ids(data)
        except Exception:
            bad_lines += 1
            return
        for kid in kids:
            walk(kid, seen)

    # Every snapshot of the conversation is its own root. The latest root drops history after a summary
    # or a rewind, so walk all parentless roots oldest first and emit each message the first time it appears.
    root = meta.get("latestRootBlobId") or (find_root(session_id) if find_root else None)
    if not isinstance(root, str) or not root:
        if not _never_sent(path, blobs):
            bad_lines += 1
    else:
        kids: dict[str, list[str]] = {}
        for bid, data in blobs.items():
            if _as_message(data) is None:
                try:
                    found = [kid for kid in _child_ids(data) if kid in blobs]
                except Exception:
                    continue
                if found:
                    kids[bid] = found
        referenced = {kid for found in kids.values() for kid in found}
        roots = [bid for bid in kids if bid not in referenced and bid != root]
        size: dict[str, int] = {}

        def count(bid: str) -> int:
            if bid not in size:
                size[bid] = 0  # cycle guard
                size[bid] = sum(count(kid) for kid in kids.get(bid, [])) if bid in kids else 1
            return size[bid]

        ordered = sorted(roots, key=lambda bid: (_root_ms(blobs[bid]) or 0, count(bid)))
        seen: set[str] = set()
        latest_ms: int | None = None
        for bid in [*ordered, root]:
            ms = _root_ms(blobs[bid]) if bid in blobs else None
            if ms is not None:
                latest_ms = ms if latest_ms is None else max(latest_ms, ms)
            stamp = _ms(ms)
            walk(bid, seen)
        ended = _ms(latest_ms)

    return ParseResult(
        session_id=session_id,
        agent="cursor",
        cwd=cwd,
        git_branch=None,
        started_at=started,
        ended_at=ended,
        turns=turns,
        tool_calls=calls,
        bad_lines=bad_lines,
    )
