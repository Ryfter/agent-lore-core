from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from agent_lore.parsers.model import ParseResult, ToolCall, Turn, key_arg, tool_class

_LIMIT = 4000


def _trim(text: str) -> str:
    return text[:_LIMIT]


def _load_meta(path: Path) -> dict:
    side = path.with_suffix(".json")
    if not side.is_file():
        return {}
    try:
        obj = json.loads(side.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return obj if isinstance(obj, dict) else {}


def _epoch(value: object) -> str | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    seconds = float(value)
    if seconds > 10_000_000_000:
        seconds /= 1000.0
    try:
        moment = datetime.fromtimestamp(seconds, timezone.utc)
    except (OverflowError, OSError, ValueError):
        return None
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _blob_text(data: object) -> str:
    if isinstance(data, str):
        return data
    if data is None:
        return ""
    return json.dumps(data, ensure_ascii=False)


def _joined_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
            continue
        if not isinstance(block, dict) or block.get("kind") not in (None, "text"):
            continue
        text = _blob_text(block.get("data"))
        if text:
            parts.append(text)
    return "\n".join(parts)


def _key_input(inp: dict) -> dict:
    if any(isinstance(inp.get(key), str) and inp.get(key) for key in ("path", "file_path", "command", "pattern")):
        return inp
    ops = inp.get("operations")
    if not isinstance(ops, list):
        return inp
    paths = [
        op.get("path")
        for op in ops
        if isinstance(op, dict) and isinstance(op.get("path"), str) and op.get("path")
    ]
    if not paths:
        return inp
    view = dict(inp)
    view["path"] = paths[0]
    return view


def parse_kiro(path: Path) -> ParseResult:
    meta = _load_meta(path)
    session_id = meta.get("session_id") if isinstance(meta.get("session_id"), str) and meta.get("session_id") else path.stem
    cwd = meta.get("cwd") if isinstance(meta.get("cwd"), str) and meta.get("cwd") else None
    started = meta.get("created_at") if isinstance(meta.get("created_at"), str) else None
    ended = meta.get("updated_at") if isinstance(meta.get("updated_at"), str) else None
    subagent = meta.get("session_created_reason") == "subagent"

    turns: list[Turn] = []
    calls: list[ToolCall] = []
    by_id: dict[str, ToolCall] = {}
    bad_lines = 0
    call_seq = 0

    try:
        fh = path.open(encoding="utf-8", errors="replace")
    except OSError:
        fh = None
    if fh is not None:
        with fh:
            for line in fh:
                raw = line.rstrip("\r\n")
                if not raw.strip():
                    continue
                try:
                    obj = json.loads(raw)
                    if not isinstance(obj, dict):
                        bad_lines += 1
                        continue
                    kind = obj.get("kind")
                    data = obj.get("data") if isinstance(obj.get("data"), dict) else {}
                    content = data.get("content") if isinstance(data.get("content"), list) else []
                    stamp = None
                    record_meta = data.get("meta")
                    if isinstance(record_meta, dict):
                        stamp = _epoch(record_meta.get("timestamp"))
                    if kind == "Prompt":
                        turns.append(
                            Turn(
                                seq=len(turns),
                                native_id=data.get("message_id") if isinstance(data.get("message_id"), str) else None,
                                ts=stamp,
                                role="user",
                                text=_trim(_joined_text(content)),
                                is_subagent=subagent,
                                user_kind="agent" if subagent else "human",
                                raw_json=raw,
                            )
                        )
                    elif kind == "AssistantMessage":
                        texts: list[str] = []
                        thoughts: list[str] = []
                        uses: list[dict] = []
                        for block in content:
                            if not isinstance(block, dict):
                                continue
                            part = block.get("kind")
                            body = block.get("data")
                            if part == "text":
                                text = _blob_text(body)
                                if text:
                                    texts.append(text)
                            elif part == "thinking" and isinstance(body, dict):
                                thought = body.get("text") if isinstance(body.get("text"), str) else ""
                                if thought:
                                    thoughts.append(thought)
                            elif part == "toolUse" and isinstance(body, dict):
                                uses.append(body)
                        turn = Turn(
                            seq=len(turns),
                            native_id=data.get("message_id") if isinstance(data.get("message_id"), str) else None,
                            ts=stamp,
                            role="assistant",
                            text=_trim("\n".join(texts)),
                            reasoning=_trim("\n".join(thoughts)) if thoughts else None,
                            is_subagent=subagent,
                            raw_json=raw,
                        )
                        turns.append(turn)
                        for body in uses:
                            name = body.get("name") if isinstance(body.get("name"), str) else ""
                            inp = body.get("input") if isinstance(body.get("input"), dict) else {}
                            origin = body.get("toolUseId") if isinstance(body.get("toolUseId"), str) and body.get("toolUseId") else f"missing-{call_seq}"
                            cid = origin if origin not in by_id else f"{origin}~{call_seq}"
                            call = ToolCall(
                                call_id=cid,
                                turn_seq=turn.seq,
                                seq=call_seq,
                                tool_name=name,
                                tool_class=tool_class(name),
                                key_arg=key_arg(name, _key_input(inp)),
                                input_json=json.dumps(inp, ensure_ascii=False),
                            )
                            call_seq += 1
                            calls.append(call)
                            by_id[cid] = call
                            if origin not in by_id:
                                by_id[origin] = call
                    elif kind == "ToolResults":
                        for block in content:
                            if not isinstance(block, dict) or block.get("kind") != "toolResult":
                                continue
                            body = block.get("data") if isinstance(block.get("data"), dict) else {}
                            cid = body.get("toolUseId")
                            call = by_id.get(cid) if isinstance(cid, str) else None
                            if call is None:
                                continue
                            text = _trim(_joined_text(body.get("content")))
                            call.result_text = text
                            status = body.get("status")
                            if isinstance(status, str) and status != "success":
                                call.is_error = True
                                call.error_text = text
                except Exception:
                    bad_lines += 1

    return ParseResult(
        session_id=session_id,
        agent="kiro",
        cwd=cwd,
        git_branch=None,
        started_at=started,
        ended_at=ended,
        turns=turns,
        tool_calls=calls,
        bad_lines=bad_lines,
    )
