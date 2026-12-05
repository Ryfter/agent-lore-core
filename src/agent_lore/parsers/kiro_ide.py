"""The Kiro editor's older (v1) chats: `workspace-sessions/<base64 folder>/<session id>.json`.

The editor later migrated most of these into the newer session store and left a `._migration-<id>.json` marker;
those are read from the new store instead (see `sources`). There are no timestamps or tool calls in this format.
"""
from __future__ import annotations

import base64
import binascii
import json
from pathlib import Path

from agent_lore.parsers.model import ParseResult, Turn

_LIMIT = 4000


def _content(value: object) -> str:
    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        return ""
    return "\n".join(b["text"] for b in value if isinstance(b, dict) and isinstance(b.get("text"), str))


def _folder(name: str) -> str | None:
    try:
        return base64.b64decode(name.replace("_", "=")).decode("utf-8") or None
    except (binascii.Error, UnicodeDecodeError, ValueError):
        return None


def parse_kiro_ide(path: Path) -> ParseResult:
    turns: list[Turn] = []
    bad = 0
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        data, bad = {}, 1
    data = data if isinstance(data, dict) else {}
    for entry in data.get("history") or []:
        message = entry.get("message") if isinstance(entry, dict) else None
        role = message.get("role") if isinstance(message, dict) else None
        if role not in ("user", "assistant"):
            bad += 1
            continue
        turns.append(Turn(
            seq=len(turns),
            native_id=message.get("id") if isinstance(message.get("id"), str) else None,
            ts=None,
            role=role,
            text=_content(message.get("content")).strip()[:_LIMIT],
            user_kind="human" if role == "user" else None,
            raw_json=json.dumps(entry, ensure_ascii=False)[:_LIMIT],
        ))
    cwd = data.get("workspaceDirectory")
    return ParseResult(
        session_id=data.get("sessionId") if isinstance(data.get("sessionId"), str) and data.get("sessionId") else path.stem,
        agent="kiro",
        cwd=cwd if isinstance(cwd, str) and cwd else _folder(path.parent.name),
        git_branch=None,
        started_at=None,
        ended_at=None,
        turns=turns,
        tool_calls=[],
        bad_lines=bad,
    )
