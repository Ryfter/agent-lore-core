"""Command Code: `~/.commandcode/projects/<folder>/<id>.jsonl`, one session per file.

A `session` record holds the folder; each `message` record holds Claude-style content blocks. Tool results come
back as user messages (`meta.source` is "tool"), and nothing marks a failed one, so the result's opening words do.
"""
from __future__ import annotations
import json
import re
from pathlib import Path

from agent_lore.parsers.claude_code import _INJECTED_PREFIXES, _opt_int, _text_of, _trim
from agent_lore.parsers.model import ParseResult, ToolCall, Turn, key_arg, tool_class

_FAILED = re.compile(r"Error: Tool |Exit code: (?!0\b)\d|Command timed out")


def parse_commandcode(path: Path) -> ParseResult:
    session_id: str | None = None
    cwd: str | None = None
    timestamps: list[str] = []
    turns: list[Turn] = []
    calls: list[ToolCall] = []
    by_id: dict[str, ToolCall] = {}
    bad_lines = 0

    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            raw = line.rstrip("\r\n")
            if not raw.strip():
                continue
            try:
                obj = json.loads(raw)
                if not isinstance(obj, dict):
                    bad_lines += 1
                    continue
                if obj.get("type") == "session":
                    session_id = session_id or obj.get("id")
                    cwd = cwd or obj.get("cwd")
                    continue
                message = obj.get("message")
                if obj.get("type") != "message" or not isinstance(message, dict):
                    continue
                ts = obj.get("timestamp") if isinstance(obj.get("timestamp"), str) else None
                if ts:
                    timestamps.append(ts)
                content = message.get("content")
                if isinstance(content, str):
                    content = [{"type": "text", "text": content}]
                blocks = [b for b in content or [] if isinstance(b, dict)]
                for block in blocks:
                    if block.get("type") == "tool_result":
                        _apply_result(block, by_id)
                if blocks and all(b.get("type") == "tool_result" for b in blocks):
                    continue
                role = str(message.get("role") or "")
                text = "\n".join(b["text"] for b in blocks if b.get("type") == "text" and isinstance(b.get("text"), str))
                thoughts = "\n".join(b["thinking"] for b in blocks
                                     if b.get("type") == "thinking" and isinstance(b.get("thinking"), str))
                meta = message.get("meta") if isinstance(message.get("meta"), dict) else {}
                kind = None
                if role == "user":
                    injected = meta.get("source", "user") != "user" or text.lstrip().startswith(_INJECTED_PREFIXES)
                    kind = "injected" if injected else "human"
                usage = obj.get("usage") if isinstance(obj.get("usage"), dict) else {}
                turn = Turn(
                    seq=len(turns), native_id=obj.get("id"), ts=ts, role=role, text=text,
                    reasoning=thoughts or None, user_kind=kind,
                    tokens_in=_opt_int(usage.get("inputTokens")),
                    tokens_out=_opt_int(usage.get("outputTokens")),
                    tokens_cache=_opt_int(usage.get("cacheReadTokens")),
                    model=obj.get("model") if isinstance(obj.get("model"), str) else None,
                    raw_json=raw,
                )
                turns.append(turn)
                for block in blocks:
                    if block.get("type") != "tool_use":
                        continue
                    name = str(block.get("name") or "")
                    inp = block.get("input") if isinstance(block.get("input"), dict) else {}
                    call = ToolCall(
                        call_id=str(block.get("id") or f"missing-{len(calls)}"), turn_seq=turn.seq, seq=len(calls),
                        tool_name=name, tool_class=tool_class(name), key_arg=key_arg(name, inp),
                        input_json=json.dumps(inp, ensure_ascii=False),
                    )
                    calls.append(call)
                    by_id[call.call_id] = call
            except Exception:
                bad_lines += 1

    return ParseResult(
        session_id=session_id or path.stem, agent="commandcode", cwd=cwd, git_branch=None,
        started_at=min(timestamps) if timestamps else None, ended_at=max(timestamps) if timestamps else None,
        turns=turns, tool_calls=calls, bad_lines=bad_lines,
    )


def _apply_result(block: dict, by_id: dict[str, ToolCall]) -> None:
    call = by_id.get(str(block.get("tool_use_id")))
    if call is None:
        return
    call.result_text = _trim(_text_of(block.get("content")))
    if _FAILED.match(call.result_text):
        call.is_error = True
        call.error_text = call.result_text
