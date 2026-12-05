from __future__ import annotations
import json
from pathlib import Path

from agent_lore.parsers.model import ParseResult, ToolCall, Turn, key_arg, tool_class

_KEEP = {"user", "assistant", "system"}
_LIMIT = 4000
_COMMAND_PREFIXES = ("<command-name>", "<command-message>")
_INJECTED_PREFIXES = (
    "<task-notification>",
    "<command-",
    "<local-command",
    "[pacekeeper",
    "[SYSTEM NOTIFICATION",
    "<system-reminder>",
    "Base directory for this skill",
    "Caveat: The messages below",
    "[Request interrupted by user",
)

def _user_kind(obj: dict, text: str) -> str:
    """Classify a user turn. Rules run in this order; the first hit wins."""
    if obj.get("isSidechain") is True:
        return "agent"
    if obj.get("isMeta") is True or obj.get("isCompactSummary") is True:
        return "injected"
    origin = obj.get("origin")
    kind = origin.get("kind") if isinstance(origin, dict) else None
    stripped = text.lstrip()
    if kind == "human":
        if stripped.startswith(_COMMAND_PREFIXES):
            return "injected"
        return "human"
    if kind is not None and kind != "human":
        return "injected"
    if obj.get("promptSource") in ("system", "sdk"):
        return "injected"
    if stripped.startswith(_INJECTED_PREFIXES):
        return "injected"
    return "human"

def _opt_int(value: object) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    return None

def _text_of(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    if isinstance(content, dict):
        text = content.get("text")
        if isinstance(text, str):
            return text
    return ""

def _trim(text: str) -> str:
    return text[:_LIMIT]

def parse_claude_code(path: Path) -> ParseResult:
    session_id: str | None = None
    cwd: str | None = None
    git_branch: str | None = None
    timestamps: list[str] = []
    turns: list[Turn] = []
    calls: list[ToolCall] = []
    by_id: dict[str, ToolCall] = {}
    bad_lines = 0
    call_seq = 0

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
                kind = obj.get("type")
                if kind not in _KEEP:
                    continue
                if session_id is None and isinstance(obj.get("sessionId"), str) and obj.get("sessionId"):
                    session_id = obj["sessionId"]
                if cwd is None and isinstance(obj.get("cwd"), str) and obj.get("cwd"):
                    cwd = obj["cwd"]
                if git_branch is None and isinstance(obj.get("gitBranch"), str) and obj.get("gitBranch"):
                    git_branch = obj["gitBranch"]
                ts = obj.get("timestamp") if isinstance(obj.get("timestamp"), str) else None
                if ts:
                    timestamps.append(ts)
                message = obj.get("message")
                if not isinstance(message, dict):
                    message = {}
                content = message.get("content")
                blocks = content if isinstance(content, list) else None
                if blocks is not None and blocks and all(isinstance(b, dict) and b.get("type") == "tool_result" for b in blocks):
                    _apply_results(blocks, by_id)
                    continue
                role = message.get("role") if isinstance(message.get("role"), str) else str(kind)
                texts: list[str] = []
                thoughts: list[str] = []
                uses: list[dict] = []
                if isinstance(content, str):
                    texts.append(content)
                elif blocks is not None:
                    for block in blocks:
                        if not isinstance(block, dict):
                            continue
                        btype = block.get("type")
                        if btype == "text" and isinstance(block.get("text"), str):
                            texts.append(block["text"])
                        elif btype == "thinking" and isinstance(block.get("thinking"), str):
                            thoughts.append(block["thinking"])
                        elif btype == "tool_use":
                            uses.append(block)
                        elif btype == "tool_result":
                            _apply_results([block], by_id)
                elif isinstance(obj.get("content"), str):
                    texts.append(obj["content"])
                usage = message.get("usage") if isinstance(message.get("usage"), dict) else {}
                turn = Turn(
                    seq=len(turns),
                    native_id=obj.get("uuid") if isinstance(obj.get("uuid"), str) else None,
                    ts=ts,
                    role=role,
                    text="\n".join(texts),
                    reasoning="\n".join(thoughts) or None,
                    is_subagent=bool(obj.get("isSidechain")),
                    tokens_in=_opt_int(usage.get("input_tokens")),
                    tokens_out=_opt_int(usage.get("output_tokens")),
                    tokens_cache=_opt_int(usage.get("cache_read_input_tokens")),
                    model=message.get("model") if isinstance(message.get("model"), str) else None,
                    raw_json=raw,
                    user_kind=_user_kind(obj, "\n".join(texts)) if role == "user" else None,
                )
                turns.append(turn)
                for block in uses:
                    name = block.get("name") if isinstance(block.get("name"), str) else ""
                    inp = block.get("input") if isinstance(block.get("input"), dict) else {}
                    cid = block.get("id") if isinstance(block.get("id"), str) and block.get("id") else f"missing-{call_seq}"
                    call = ToolCall(
                        call_id=cid,
                        turn_seq=turn.seq,
                        seq=call_seq,
                        tool_name=name,
                        tool_class=tool_class(name),
                        key_arg=key_arg(name, inp),
                        input_json=json.dumps(inp, ensure_ascii=False),
                    )
                    call_seq += 1
                    calls.append(call)
                    by_id[cid] = call
            except Exception:
                bad_lines += 1

    return ParseResult(
        session_id=session_id or path.stem,
        agent="claude_code",
        cwd=cwd,
        git_branch=git_branch,
        started_at=min(timestamps) if timestamps else None,
        ended_at=max(timestamps) if timestamps else None,
        turns=turns,
        tool_calls=calls,
        bad_lines=bad_lines,
    )

def _apply_results(blocks: list[dict], by_id: dict[str, ToolCall]) -> None:
    for block in blocks:
        if not isinstance(block, dict) or block.get("type") != "tool_result":
            continue
        cid = block.get("tool_use_id")
        call = by_id.get(cid) if isinstance(cid, str) else None
        if call is None:
            continue
        text = _trim(_text_of(block.get("content")))
        call.result_text = text
        if block.get("is_error") is True:
            call.is_error = True
            call.error_text = text
