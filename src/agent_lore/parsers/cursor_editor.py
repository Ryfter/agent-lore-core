"""The Cursor editor (not the CLI): every chat lives in one `globalStorage/state.vscdb`, so this returns a list.

`cursorDiskKV` holds `composerData:<chat>` (the chat and its ordered message headers) and
`bubbleId:<chat>:<message>` (one message each). `composerHeaders` maps a chat to a workspace, whose folder is in
`workspaceStorage/<workspace>/workspace.json` beside `globalStorage`.
"""
from __future__ import annotations

import json
import shutil
import sqlite3
import tempfile
from pathlib import Path
from urllib.parse import unquote, urlparse

from agent_lore.parsers.cursor import _args, _classify_user, _ms, _result_text
from agent_lore.parsers.model import ParseResult, ToolCall, Turn, key_arg, tool_class

_LIMIT = 4000


def _trim(text: str) -> str:
    return text[:_LIMIT]


def _json(value: object) -> object:
    if isinstance(value, (bytes, bytearray)):
        value = bytes(value).decode("utf-8", errors="replace")
    if not isinstance(value, str):
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return None


def _folder(uri: object) -> str | None:
    """`file:///d%3A/Dev/app` → `d:/Dev/app`; `file:///Users/me/Dev` → `/Users/me/Dev`."""
    if not isinstance(uri, str) or not uri.startswith("file://"):
        return None
    path = unquote(urlparse(uri).path)
    if len(path) > 2 and path[0] == "/" and path[2] == ":":
        path = path[1:]
    return path or None


def _workspaces(path: Path, con: sqlite3.Connection) -> dict[str, str]:
    """Chat id → workspace folder."""
    try:
        rows = con.execute("SELECT composerId, workspaceId FROM composerHeaders").fetchall()
    except sqlite3.Error:
        return {}
    storage = path.parent.parent / "workspaceStorage"
    folders: dict[str, str | None] = {}
    found: dict[str, str] = {}
    for chat, workspace in rows:
        if not isinstance(workspace, str) or not workspace:
            continue
        if workspace not in folders:
            meta = storage / workspace / "workspace.json"
            try:
                folders[workspace] = _folder(json.loads(meta.read_text(encoding="utf-8")).get("folder"))
            except (OSError, json.JSONDecodeError, AttributeError):
                folders[workspace] = None
        if folders[workspace]:
            found[str(chat)] = folders[workspace]
    return found


def _chat(data: dict, bubbles: dict[str, object], cwd: str | None) -> ParseResult:
    chat = str(data.get("composerId"))
    sub = isinstance(data.get("subagentInfo"), dict)
    turns: list[Turn] = []
    calls: list[ToolCall] = []
    bad = 0
    open_turn: Turn | None = None  # the assistant turn tool calls attach to
    last_ts: str | None = None

    def add(role: str, text: str, bubble: dict, raw: str, kind: str | None = None) -> Turn:
        tokens = bubble.get("tokenCount") if isinstance(bubble.get("tokenCount"), dict) else {}
        model = (bubble.get("modelInfo") or {}).get("modelName") if isinstance(bubble.get("modelInfo"), dict) else None
        turn = Turn(
            seq=len(turns),
            native_id=bubble.get("bubbleId") if isinstance(bubble.get("bubbleId"), str) else None,
            ts=bubble.get("createdAt") if isinstance(bubble.get("createdAt"), str) else None,
            role=role,
            text=_trim(text),
            is_subagent=sub,
            user_kind=kind,
            tokens_in=tokens.get("inputTokens") or None,
            tokens_out=tokens.get("outputTokens") or None,
            model=model if model and model != "default" else None,
            raw_json=_trim(raw),
        )
        turns.append(turn)
        return turn

    for header in data.get("fullConversationHeadersOnly") or []:
        bid = header.get("bubbleId") if isinstance(header, dict) else None
        raw = bubbles.get(f"bubbleId:{chat}:{bid}")
        bubble = _json(raw)
        if not isinstance(bubble, dict):
            bad += 1
            continue
        if isinstance(bubble.get("createdAt"), str):
            last_ts = bubble["createdAt"]
        raw_text = raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
        text = bubble.get("text") if isinstance(bubble.get("text"), str) else ""
        if bubble.get("type") == 1:
            body, kind = _classify_user(text)
            add("user", body, bubble, raw_text, kind)
            open_turn = None
            continue
        thinking = bubble.get("thinking")
        reasoning = thinking.get("text") if isinstance(thinking, dict) and isinstance(thinking.get("text"), str) else ""
        if text.strip() or reasoning.strip():
            open_turn = add("assistant", text.strip(), bubble, raw_text)
            if reasoning.strip():
                open_turn.reasoning = _trim(reasoning.strip())
        tool = bubble.get("toolFormerData")
        if not isinstance(tool, dict) or not isinstance(tool.get("name"), str) or not tool["name"]:
            continue
        if open_turn is None:
            open_turn = add("assistant", "", bubble, raw_text)
        args, input_json = _args(tool.get("rawArgs") if tool.get("rawArgs") is not None else tool.get("params"))
        error = tool.get("error")
        is_error = tool.get("status") == "error" or bool(error)
        name = tool["name"]
        calls.append(ToolCall(
            call_id=str(tool.get("toolCallId") or f"missing-{len(calls)}"),
            turn_seq=open_turn.seq,
            seq=len(calls),
            tool_name=name,
            tool_class=tool_class(name),
            key_arg=key_arg(name, args),
            input_json=input_json,
            result_text=_trim(_result_text(tool.get("result"))) if tool.get("result") is not None else None,
            is_error=is_error,
            error_text=_trim(_result_text(error)) if error else None,
        ))

    return ParseResult(
        session_id=chat,
        agent="cursor",
        cwd=cwd,
        git_branch=None,
        started_at=_ms(data.get("createdAt")) or (turns[0].ts if turns else None),
        ended_at=last_ts or _ms(data.get("lastUpdatedAt")),
        turns=turns,
        tool_calls=calls,
        bad_lines=bad,
    )


def parse_cursor_editor(path: Path) -> list[ParseResult]:
    """Copy the db (and its WAL) and read the copy, like the CLI store. The original is never opened."""
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "state.vscdb"
        shutil.copy2(path, dest)
        for suffix in ("-wal", "-shm"):
            side = path.with_name(path.name + suffix)
            if side.is_file():
                shutil.copy2(side, dest.with_name(dest.name + suffix))
        con = sqlite3.connect(dest)
        try:
            chats = [_json(v) for (v,) in con.execute("SELECT value FROM cursorDiskKV WHERE key LIKE 'composerData:%'")]
            chats = [c for c in chats if isinstance(c, dict) and c.get("composerId") and c.get("fullConversationHeadersOnly")]
            bubbles = dict(con.execute("SELECT key, value FROM cursorDiskKV WHERE key LIKE 'bubbleId:%'").fetchall())
            folders = _workspaces(path, con)
        finally:
            con.close()
    chats.sort(key=lambda c: str(c["composerId"]))
    return [_chat(c, bubbles, folders.get(str(c["composerId"]))) for c in chats]
