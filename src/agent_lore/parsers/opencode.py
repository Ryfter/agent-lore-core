"""OpenCode: every session lives in one SQLite db, so this returns a list (one ParseResult per session).

Reads the collected snapshot (login and share tables already dropped, see `sources.OPENCODE_DROP_TABLES`), never a
live db, and opens it read-only. Tables used: `session` (parent_id marks a sub-agent), `message` (`data` JSON: role,
modelID, tokens) and `part` (`data` JSON: text | reasoning | tool, plus step-*/patch parts that carry no content).
"""
from __future__ import annotations

import json
import sqlite3
import warnings
from pathlib import Path

from agent_lore.parsers.cursor import _args, _classify_user, _ms, _result_text
from agent_lore.parsers.model import ParseResult, ToolCall, Turn, key_arg, tool_class

# Newest `migration.id` whose schema this parser was written against. A newer one only warns.
KNOWN_MIGRATION = "20260622202450_simplify_session_input"
_LIMIT = 4000


def _trim(text: str) -> str:
    return text[:_LIMIT]


def _obj(value: object) -> dict | None:
    if isinstance(value, (bytes, bytearray)):
        value = bytes(value).decode("utf-8", errors="replace")
    if not isinstance(value, str):
        return None
    try:
        found = json.loads(value)
    except json.JSONDecodeError:
        return None
    return found if isinstance(found, dict) else None


def _int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _check_schema(con: sqlite3.Connection, path: Path) -> None:
    try:
        row = con.execute("SELECT max(id) FROM migration").fetchone()
    except sqlite3.Error:
        return
    newest = row[0] if row else None
    if isinstance(newest, str) and newest > KNOWN_MIGRATION:
        warnings.warn(
            f"{path.name}: OpenCode schema {newest} is newer than the {KNOWN_MIGRATION} this parser knows; "
            "parsing anyway, check that sessions still look right",
            stacklevel=3,
        )


def _tool_call(part: dict, turn_seq: int, seq: int) -> ToolCall | None:
    name = part.get("tool")
    if not isinstance(name, str) or not name:
        return None
    state = part.get("state") if isinstance(part.get("state"), dict) else {}
    args, input_json = _args(state.get("input"))
    output, error = state.get("output"), state.get("error")
    is_error = state.get("status") == "error" or bool(error)
    return ToolCall(
        call_id=str(part.get("callID") or part.get("id") or f"missing-{seq}"),
        turn_seq=turn_seq,
        seq=seq,
        tool_name=name,
        tool_class=tool_class(name),
        key_arg=key_arg(name, args),
        input_json=input_json,
        result_text=_trim(_result_text(output)) if output is not None else None,
        is_error=is_error,
        error_text=_trim(_result_text(error)) if error else None,
    )


def _session(con: sqlite3.Connection, row: tuple) -> ParseResult | None:
    sid, parent, directory, created, updated = row
    turns: list[Turn] = []
    calls: list[ToolCall] = []
    bad = 0
    parts_by_message: dict[str, list[dict]] = {}
    for message_id, data in con.execute(
        "SELECT message_id, data FROM part WHERE session_id = ? ORDER BY time_created, id", (sid,)
    ):
        part = _obj(data)
        if part is None:
            bad += 1
            continue
        parts_by_message.setdefault(message_id, []).append(part)

    last_ts: str | None = None
    for message_id, made, data in con.execute(
        "SELECT id, time_created, data FROM message WHERE session_id = ? ORDER BY time_created, id", (sid,)
    ):
        message = _obj(data)
        if message is None:
            bad += 1
            continue
        parts = parts_by_message.get(message_id, [])
        text = "\n\n".join(p["text"].strip() for p in parts if p.get("type") == "text" and isinstance(p.get("text"), str) and p["text"].strip())
        thinking = "\n\n".join(p["text"].strip() for p in parts if p.get("type") == "reasoning" and isinstance(p.get("text"), str) and p["text"].strip())
        tools = [p for p in parts if p.get("type") == "tool"]
        role = "user" if message.get("role") == "user" else "assistant"
        if role == "user" and not text:
            continue
        if not (text or thinking or tools):
            continue
        tokens = message.get("tokens") if isinstance(message.get("tokens"), dict) else {}
        cache = tokens.get("cache") if isinstance(tokens.get("cache"), dict) else {}
        model = message.get("modelID")
        if not isinstance(model, str) and isinstance(message.get("model"), dict):
            model = message["model"].get("modelID")
        kind = None
        if role == "user":
            text, kind = _classify_user(text)
        ts = _ms(made)
        last_ts = ts or last_ts
        turn = Turn(
            seq=len(turns),
            native_id=message_id,
            ts=ts,
            role=role,
            text=_trim(text),
            reasoning=_trim(thinking) if thinking else None,
            is_subagent=parent is not None,
            user_kind=kind,
            tokens_in=_int(tokens.get("input")),
            tokens_out=_int(tokens.get("output")),
            tokens_cache=_int(cache.get("read")),
            model=model if isinstance(model, str) and model else None,
            raw_json=_trim(data if isinstance(data, str) else ""),
        )
        turns.append(turn)
        for part in tools:
            call = _tool_call(part, turn.seq, len(calls))
            if call is not None:
                calls.append(call)

    if not turns:
        return None
    return ParseResult(
        session_id=str(sid),
        agent="opencode",
        cwd=directory if isinstance(directory, str) and directory else None,
        git_branch=None,
        started_at=_ms(created) or turns[0].ts,
        ended_at=_ms(updated) or last_ts,
        turns=turns,
        tool_calls=calls,
        bad_lines=bad,
    )


def parse_opencode(path: Path) -> list[ParseResult]:
    """One ParseResult per session that has content, ordered by session id. The snapshot is opened `mode=ro`."""
    con = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        _check_schema(con, path)
        rows = con.execute(
            "SELECT id, parent_id, directory, time_created, time_updated FROM session ORDER BY id"
        ).fetchall()
        results = [_session(con, row) for row in rows]
    finally:
        con.close()
    return [r for r in results if r is not None]
