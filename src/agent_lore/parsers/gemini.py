from __future__ import annotations

import json
import shutil
import sqlite3
import tempfile
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

from agent_lore.parsers import protowire as pw
from agent_lore.parsers.model import ParseResult, ToolCall, Turn, key_arg, tool_class

_LIMIT = 4000
_DROP = {"toolAction", "toolSummary"}
_CWD_KEYS = ("SearchDirectory", "Cwd", "cwd")


def _trim(text: str) -> str:
    return text[:_LIMIT]


def _as_text(value: object) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    return json.dumps(value, ensure_ascii=False)


def _strip_request(text: str) -> str:
    return text.replace("<USER_REQUEST>", "").replace("</USER_REQUEST>", "").strip()


def _native_id(path: Path) -> str:
    for parent in path.parents:
        if parent.parent.name == "brain":
            return parent.name
    return path.stem


def _build(records: Iterable[tuple[str, dict | None]]) -> tuple[list[Turn], list[ToolCall], str | None, int]:
    """Turns and calls from transcript-shaped records: {type, source, status, created_at, content, thinking,
    tool_calls: [{name, args, id?}], call_id?}. A None record is a line that didn't parse.

    Any model step after a planner step is that step's tool output: the one with the same call id, else the oldest
    unanswered call. Outputs belong to the latest planner step; older unanswered calls stay without a result.
    """
    turns: list[Turn] = []
    calls: list[ToolCall] = []
    pending: list[ToolCall] = []
    cwd: str | None = None
    bad_lines = 0

    def add_turn(role: str, text: str, raw: str, ts: str | None, reasoning: str | None, user_kind: str | None) -> Turn:
        turn = Turn(
            seq=len(turns),
            native_id=None,
            ts=ts,
            role=role,
            text=_trim(text),
            reasoning=_trim(reasoning) if reasoning else None,
            raw_json=raw,
            user_kind=user_kind,
        )
        turns.append(turn)
        return turn

    for raw, obj in records:
        if not isinstance(obj, dict):
            bad_lines += 1
            continue
        try:
            kind = obj.get("type")
            ts = obj.get("created_at") if isinstance(obj.get("created_at"), str) else None
            content = _as_text(obj.get("content"))
            if kind == "USER_INPUT":
                pending.clear()
                add_turn("user", _strip_request(content), raw, ts, None, "human")
                continue
            if kind == "PLANNER_RESPONSE":
                pending.clear()
                thinking = obj.get("thinking") if isinstance(obj.get("thinking"), str) and obj.get("thinking") else None
                turn = add_turn("assistant", content, raw, ts, thinking, None)
                tool_calls = obj.get("tool_calls")
                if not isinstance(tool_calls, list):
                    continue
                for tc in tool_calls:
                    if not isinstance(tc, dict):
                        continue
                    name = tc.get("name") if isinstance(tc.get("name"), str) else ""
                    args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
                    cleaned = {k: v for k, v in args.items() if k not in _DROP}
                    if cwd is None:
                        for key in _CWD_KEYS:
                            value = cleaned.get(key)
                            if isinstance(value, str) and value:
                                cwd = value
                                break
                    call = ToolCall(
                        call_id=tc["id"] if isinstance(tc.get("id"), str) and tc["id"] else f"missing-{len(calls)}",
                        turn_seq=turn.seq,
                        seq=len(calls),
                        tool_name=name,
                        tool_class=tool_class(name),
                        key_arg=key_arg(name, cleaned),
                        input_json=json.dumps(cleaned, ensure_ascii=False),
                    )
                    calls.append(call)
                    pending.append(call)
                continue
            if obj.get("source") == "MODEL" and pending:
                wanted = obj.get("call_id")
                call = next((c for c in pending if c.call_id == wanted), pending[0])
                pending.remove(call)
                text = _trim(content)
                call.result_text = text
                if obj.get("status") == "ERROR":
                    call.is_error = True
                    error = obj.get("error")  # content repeats it under "Created At: … Completed At: …"
                    call.error_text = _trim(error) if isinstance(error, str) and error.strip() else text
                continue
            add_turn("system", content, raw, ts, None, None)
        except Exception:
            bad_lines += 1
    return turns, calls, cwd, bad_lines


def _lines(path: Path) -> Iterable[tuple[str, dict | None]]:
    try:
        fh = path.open(encoding="utf-8", errors="replace")
    except OSError:
        return
    with fh:
        for line in fh:
            raw = line.rstrip("\r\n")
            if not raw.strip():
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                obj = None
            yield raw, obj if isinstance(obj, dict) else None


def _result(path: Path, session_id: str, records: Iterable[tuple[str, dict | None]], cwd: str | None = None) -> ParseResult:
    turns, calls, found_cwd, bad_lines = _build(records)
    return ParseResult(
        session_id=session_id,
        agent="gemini",
        cwd=found_cwd or cwd,
        git_branch=None,
        started_at=turns[0].ts if turns else None,
        ended_at=turns[-1].ts if turns else None,
        turns=turns,
        tool_calls=calls,
        bad_lines=bad_lines,
    )


# Antigravity's conversation databases (`conversations/<id>.db`): one row per step, each a protobuf message.
# Field numbers were read off steps whose readable transcript_full.jsonl also exists.
_STEP = {
    5: "CODE_ACTION", 7: "GREP_SEARCH", 8: "VIEW_FILE", 9: "LIST_DIRECTORY", 14: "USER_INPUT",
    15: "PLANNER_RESPONSE", 17: "ERROR_MESSAGE", 21: "RUN_COMMAND", 23: "CHECKPOINT", 31: "READ_URL_CONTENT",
    33: "SEARCH_WEB", 90: "EPHEMERAL_MESSAGE", 98: "CONVERSATION_HISTORY", 99: "KNOWLEDGE_ARTIFACTS",
    101: "SYSTEM_MESSAGE", 132: "GENERIC", 138: "ASK_QUESTION",
}
_STATUS = {2: "RUNNING", 3: "DONE", 7: "ERROR"}
# Top-level fields every step shares (type, status, metadata, permissions…); what's left is the step's own payload.
_COMMON = {1, 4, 5, 6, 31, 56, 133, 147, 148}
# Where a step keeps its text, when known. GENERIC's result is 140.2.1 (140.2.6 holds a copy of the whole step).
_TEXT_AT = {
    132: (140, 2, 1), 23: (30, 4), 90: (103, 1), 98: (111, 1), 17: (24, 3, 2), 101: (114, 1),
}


def _ts(step: bytes) -> str | None:
    seconds = pw.first(step, 5, 1, 1)
    if not isinstance(seconds, int):
        return None
    nanos = pw.first(step, 5, 1, 2)
    moment = datetime.fromtimestamp(seconds, timezone.utc)
    millis = (nanos // 1_000_000) if isinstance(nanos, int) else 0
    return moment.strftime("%Y-%m-%dT%H:%M:%S.") + f"{millis:03d}Z"


def _payload_text(step_type: int, step: bytes) -> str:
    """The step's own text: a known field, else the longest string in its payload."""
    known = pw.text(step, *_TEXT_AT[step_type]) if step_type in _TEXT_AT else None
    if known:
        return known
    found: list[str] = []
    for number, wire, value in pw.message(step):
        if number in _COMMON or wire != 2 or not isinstance(value, bytes):
            continue
        plain = pw.plain(value)
        found.extend([plain] if plain is not None else pw.strings(value))
    return max(found, key=len, default="")


def _step_record(step_type: int, status: int, step: bytes) -> dict:
    record: dict = {
        "type": _STEP.get(step_type, f"STEP_{step_type}"),
        "status": _STATUS.get(status, str(status)),
        "created_at": _ts(step),
    }
    if step_type == 14:
        record["source"] = "USER_EXPLICIT"
        record["content"] = pw.text(step, 19, 2) or pw.text(step, 19, 3, 1) or ""
    elif step_type == 15:
        record["source"] = "MODEL"
        record["content"] = pw.text(step, 20, 1) or ""
        record["thinking"] = pw.text(step, 20, 3) or ""
        calls = []
        for call in pw.every(step, 20, 7):
            try:
                args = json.loads(pw.text(call, 3) or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append({"id": pw.text(call, 1), "name": pw.text(call, 2) or "", "args": args if isinstance(args, dict) else {}})
        record["tool_calls"] = calls
    elif pw.first(step, 5, 4, 2) is not None:  # a tool step names the call it answers
        record["source"] = "MODEL"
        record["call_id"] = pw.text(step, 5, 4, 1)
        record["content"] = _payload_text(step_type, step)
    else:
        record["source"] = "SYSTEM"
        record["content"] = _payload_text(step_type, step)
    return record


def _workspace(path: Path, session_id: str) -> str | None:
    """conversation_summaries.db beside conversations/ lists each conversation's workspace folder(s)."""
    summaries = path.parent.parent / "conversation_summaries.db"
    if not summaries.is_file():
        return None
    try:
        con = sqlite3.connect(f"file:{summaries}?mode=ro&immutable=1", uri=True)
        try:
            row = con.execute(
                "SELECT workspace_uris FROM conversation_summaries WHERE conversation_id = ?", [session_id]
            ).fetchone()
        finally:
            con.close()
        uris = json.loads(row[0]) if row and row[0] else []
    except (sqlite3.Error, json.JSONDecodeError):
        return None
    from agent_lore.parsers.cursor_editor import _folder
    return next((f for u in uris if (f := _folder(u))), None)


def parse_antigravity_db(path: Path) -> ParseResult:
    """Read a copy (with its WAL) so the collected original is never touched."""
    rows: list = []
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / path.name
        try:
            shutil.copy2(path, dest)
            for suffix in ("-wal", "-shm"):
                side = path.with_name(path.name + suffix)
                if side.is_file():
                    shutil.copy2(side, dest.with_name(dest.name + suffix))
            con = sqlite3.connect(dest)
            try:
                rows = con.execute("SELECT idx, step_type, status, step_payload FROM steps ORDER BY idx").fetchall()
            finally:
                con.close()
        except (OSError, sqlite3.Error):
            rows = []
    records: list[tuple[str, dict | None]] = []
    for idx, step_type, status, payload in rows:
        if not isinstance(payload, (bytes, bytearray)) or not pw.message(payload):
            records.append(("", None))
            continue
        record = _step_record(int(step_type), int(status), bytes(payload))
        records.append((_trim(json.dumps({"step_index": idx, **record}, ensure_ascii=False)), record))
    return _result(path, path.stem, records, _workspace(path, path.stem))


def parse_gemini(path: Path) -> ParseResult:
    if path.suffix == ".db":
        return parse_antigravity_db(path)
    return _result(path, _native_id(path), _lines(path))
