"""Kiro's newer session store, shared by the editor and the CLI's workspace sessions.

`sessions/<hash>/<dir>/messages.jsonl` with `session.json` beside it; a subagent's log is
`<dir>/sub-executions/<id>.jsonl` in the same line format. Each line is `{"id", "timestamp", "payload": {"type", …}}`.
"""
from __future__ import annotations

import json
from pathlib import Path

from agent_lore.parsers.model import ParseResult, ToolCall, Turn, key_arg, tool_class

_LIMIT = 4000
_INJECTED = ("<original_user_request>", "<session_context>", "<system", "<steering")


def _trim(text: str) -> str:
    return text[:_LIMIT]


def _text(value: object) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    return json.dumps(value, ensure_ascii=False)


def _meta(path: Path) -> dict:
    side = (path.parent.parent if path.parent.name == "sub-executions" else path.parent) / "session.json"
    try:
        obj = json.loads(side.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return obj if isinstance(obj, dict) else {}


def parse_kiro_workspace(path: Path) -> ParseResult:
    sub = path.parent.name == "sub-executions"
    meta = _meta(path)
    turns: list[Turn] = []
    calls: list[ToolCall] = []
    by_id: dict[str, ToolCall] = {}
    bad_lines = 0
    last_ts: str | None = None
    current: Turn | None = None  # the assistant turn that Say/Reasoning text and tool calls join

    def add(role: str, text: str, ts: str | None, raw: str, kind: str | None = None) -> Turn:
        turn = Turn(seq=len(turns), native_id=None, ts=ts, role=role, text=_trim(text), is_subagent=sub,
                    user_kind=kind, raw_json=_trim(raw))
        turns.append(turn)
        return turn

    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        lines = []
    for raw in lines:
        if not raw.strip():
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            bad_lines += 1  # the last line can be cut off mid-write
            continue
        payload = obj.get("payload") if isinstance(obj, dict) else None
        if not isinstance(payload, dict):
            bad_lines += 1
            continue
        ts = obj.get("timestamp") if isinstance(obj.get("timestamp"), str) else None
        last_ts = ts or last_ts
        kind = payload.get("type")
        if kind == "user":
            text = _text(payload.get("content")).strip()
            add("user", text, ts, raw, "injected" if text.startswith(_INJECTED) else "human")
            current = None
        elif kind == "session_start":
            add("system", _text(payload.get("content")), ts, raw)
            current = None
        elif kind == "turn_start":
            current = None
        elif kind == "assistant":
            text = _text(payload.get("content")).strip()
            reasoning = payload.get("operationType") == "Reasoning"
            if reasoning and text in ("", "..."):
                continue
            if current is None:
                current = add("assistant", "", ts, raw)
            if reasoning:
                current.reasoning = _trim(f"{current.reasoning}\n\n{text}" if current.reasoning else text)
            elif text:
                current.text = _trim(f"{current.text}\n\n{text}" if current.text else text)
            model = ((payload.get("_meta") or {}).get("kiro") or {}).get("modelId") if isinstance(payload.get("_meta"), dict) else None
            if isinstance(model, str) and model:
                current.model = model
        elif kind == "tool_call":
            if current is None:
                current = add("assistant", "", ts, raw)
            name = _text(payload.get("toolName"))
            args = payload.get("args") if isinstance(payload.get("args"), dict) else {}
            call = ToolCall(
                call_id=_text(payload.get("toolCallId")) or f"missing-{len(calls)}",
                turn_seq=current.seq,
                seq=len(calls),
                tool_name=name,
                tool_class=tool_class(name),
                key_arg=key_arg(name, args),
                input_json=json.dumps(args, ensure_ascii=False),
            )
            calls.append(call)
            by_id[call.call_id] = call
        elif kind == "tool_result":
            call = by_id.get(_text(payload.get("toolCallId")))
            if call is None:
                continue
            text = _trim(_text(payload.get("content")))
            call.result_text = text
            if payload.get("success") is False:
                call.is_error = True
                call.error_text = text
        # turn_end, usage/metadata, approvals, tombstones, notes, steering and subagent markers carry no turn;
        # a subagent's own log is parsed from its sub-executions file.

    created = meta.get("createdAt") if isinstance(meta.get("createdAt"), str) else None
    paths = meta.get("workspacePaths") if isinstance(meta.get("workspacePaths"), list) else []
    return ParseResult(
        session_id=path.stem if sub else path.parent.name,
        agent="kiro",
        cwd=next((p for p in paths if isinstance(p, str) and p), None),
        git_branch=None,
        started_at=(None if sub else created) or (turns[0].ts if turns else None),
        ended_at=last_ts,
        turns=turns,
        tool_calls=calls,
        bad_lines=bad_lines,
    )
