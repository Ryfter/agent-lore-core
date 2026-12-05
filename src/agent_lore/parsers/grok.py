from __future__ import annotations

import json
from pathlib import Path

from agent_lore.parsers.model import ParseResult, ToolCall, Turn, key_arg, tool_class

_LIMIT = 4000
_INJECTED = ("<user_info>", "<rules>", "<system-reminder>")
_HEADLESS = "There is no human operator"


def _trim(text: str) -> str:
    return text[:_LIMIT]


def _text_of(content: object) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
            parts.append(block["text"])
    return "\n".join(parts)


def _load_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return obj if isinstance(obj, dict) else None


def _error_ids(path: Path) -> tuple[set[str], int]:
    """tool_call ids whose events.jsonl outcome is not success, plus the count of unreadable lines."""
    events = path.with_name("events.jsonl")
    found: set[str] = set()
    bad = 0
    if not events.is_file():
        return found, bad
    try:
        fh = events.open(encoding="utf-8", errors="replace")
    except OSError:
        return found, bad
    with fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                bad += 1
                continue
            if not isinstance(obj, dict):
                bad += 1
                continue
            if obj.get("type") != "tool_completed":
                continue
            outcome = obj.get("outcome")
            cid = obj.get("tool_call_id")
            if isinstance(outcome, str) and outcome != "success" and isinstance(cid, str) and cid:
                found.add(cid)
    return found, bad


def _strip_query(text: str) -> str:
    """Return the text inside a <user_query> wrapper (close tag optional), else the text unchanged."""
    if "<user_query>" not in text:
        return text
    start = text.find("<user_query>") + len("<user_query>")
    end = text.find("</user_query>", start)
    return (text[start:] if end < 0 else text[start:end]).strip()


def _user_kind(obj: dict, text: str, headless: bool) -> str:
    if obj.get("synthetic_reason"):
        return "injected"
    if text.lstrip().startswith(_INJECTED):
        return "injected"
    if headless:
        return "agent"
    return "human"


def _arguments(value: object) -> tuple[dict, str]:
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


def parse_grok(path: Path) -> ParseResult:
    summary = _load_json(path.with_name("summary.json")) or {}
    info = summary.get("info") if isinstance(summary.get("info"), dict) else {}
    session_id = info.get("id") if isinstance(info.get("id"), str) and info.get("id") else path.parent.name
    cwd = info.get("cwd") if isinstance(info.get("cwd"), str) and info.get("cwd") else None
    if cwd is None and isinstance(summary.get("git_root_dir"), str) and summary.get("git_root_dir"):
        cwd = summary["git_root_dir"]
    git_branch = summary.get("head_branch") if isinstance(summary.get("head_branch"), str) and summary.get("head_branch") else None
    started = summary.get("created_at") if isinstance(summary.get("created_at"), str) else None
    ended = summary.get("updated_at") if isinstance(summary.get("updated_at"), str) else None
    fallback_model = summary.get("current_model_id") if isinstance(summary.get("current_model_id"), str) else None
    error_ids, bad_events = _error_ids(path)

    turns: list[Turn] = []
    calls: list[ToolCall] = []
    by_id: dict[str, ToolCall] = {}
    by_origin: dict[str, ToolCall] = {}
    pending: list[str] = []
    headless = False
    bad_lines = bad_events
    call_seq = 0

    def add_turn(role: str, text: str, raw: str, reasoning: str | None, model: str | None, user_kind: str | None) -> Turn:
        turn = Turn(
            seq=len(turns),
            native_id=None,
            ts=None,
            role=role,
            text=_trim(text),
            reasoning=_trim(reasoning) if reasoning else None,
            model=model,
            raw_json=raw,
            user_kind=user_kind,
        )
        turns.append(turn)
        return turn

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
                    kind = obj.get("type")
                    if kind == "system":
                        text = _text_of(obj.get("content"))
                        if _HEADLESS in text:
                            headless = True
                        add_turn("system", text, raw, None, None, None)
                    elif kind == "user":
                        text = _text_of(obj.get("content"))
                        user_kind = _user_kind(obj, text, headless)
                        if user_kind != "injected":
                            text = _strip_query(text)
                        add_turn("user", text, raw, None, None, user_kind)
                    elif kind == "reasoning":
                        summary_text: list[str] = []
                        items = obj.get("summary")
                        if isinstance(items, list):
                            for item in items:
                                if isinstance(item, dict) and isinstance(item.get("text"), str) and item["text"]:
                                    summary_text.append(item["text"])
                        if summary_text:
                            pending.append("\n".join(summary_text))
                    elif kind == "assistant":
                        text = obj.get("content") if isinstance(obj.get("content"), str) else _text_of(obj.get("content"))
                        model = obj.get("model_id") if isinstance(obj.get("model_id"), str) and obj.get("model_id") else fallback_model
                        reasoning = "\n".join(pending) if pending else None
                        pending.clear()
                        turn = add_turn("assistant", text, raw, reasoning, model, None)
                        tool_calls = obj.get("tool_calls")
                        if not isinstance(tool_calls, list):
                            continue
                        for tc in tool_calls:
                            if not isinstance(tc, dict):
                                continue
                            name = tc.get("name") if isinstance(tc.get("name"), str) else ""
                            inp, input_json = _arguments(tc.get("arguments"))
                            origin = tc.get("id") if isinstance(tc.get("id"), str) and tc.get("id") else f"missing-{call_seq}"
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
                            by_origin[origin] = call
                    elif kind == "tool_result":
                        cid = obj.get("tool_call_id")
                        call = by_origin.get(cid) if isinstance(cid, str) else None
                        if call is None:
                            continue
                        content = obj.get("content")
                        text = content if isinstance(content, str) else (
                            "" if content is None else json.dumps(content, ensure_ascii=False)
                        )
                        trimmed = _trim(text)
                        call.result_text = trimmed
                        if isinstance(cid, str) and cid in error_ids:
                            call.is_error = True
                            call.error_text = trimmed
                    # backend_tool_call and anything else are ignored
                except Exception:
                    bad_lines += 1

    for origin, call in by_origin.items():
        if origin in error_ids and not call.is_error:
            call.is_error = True
            call.error_text = call.result_text

    if turns and started and turns[0].ts is None:
        turns[0].ts = started

    return ParseResult(
        session_id=session_id,
        agent="grok",
        cwd=cwd,
        git_branch=git_branch,
        started_at=started,
        ended_at=ended,
        turns=turns,
        tool_calls=calls,
        bad_lines=bad_lines,
    )
