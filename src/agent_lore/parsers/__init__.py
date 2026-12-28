from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from contextlib import closing
from dataclasses import replace
from pathlib import Path

from agent_lore.parsers.apps import (parse_anythingllm, parse_copilot, parse_grok_bot, parse_kiro_cli_db,
                                     parse_lmstudio, parse_omi_agent, parse_perplexity, parse_pi, parse_unsloth)
from agent_lore.parsers.claude_code import parse_claude_code
from agent_lore.parsers.codex import parse_codex
from agent_lore.parsers.commandcode import parse_commandcode
from agent_lore.parsers.cursor import parse_cursor as _parse_cursor_store
from agent_lore.parsers.cursor_editor import parse_cursor_editor
from agent_lore.parsers.gemini import parse_gemini
from agent_lore.parsers.grok import parse_grok
from agent_lore.parsers.kiro import parse_kiro as _parse_kiro_cli
from agent_lore.parsers.kiro_ide import parse_kiro_ide
from agent_lore.parsers.kiro_workspace import parse_kiro_workspace
from agent_lore.parsers.opencode import parse_opencode
from agent_lore.parsers.model import ParseResult, ToolCall, Turn, key_arg, tool_class

def _cursor_editor(path: Path) -> bool:
    return path.name == "state.vscdb" and path.parent.name == "globalStorage"


def _kiro_workspace(path: Path) -> bool:
    """`sessions/<hash>/<dir>/messages.jsonl`, or a subagent log in `<dir>/sub-executions/`."""
    if path.suffix != ".jsonl":
        return False
    if path.parent.name == "sub-executions":
        return True
    return path.name == "messages.jsonl" and path.parent.parent.parent.name == "sessions"


def _kiro_ide(path: Path) -> bool:
    """A v1 editor chat, unless the editor migrated it to the newer store (it leaves a marker beside it)."""
    if path.suffix != ".json" or path.parent.parent.name != "workspace-sessions":
        return False
    if path.name == "sessions.json" or path.name.startswith("._"):
        return False
    return not path.with_name(f"._migration-{path.name}").exists()


def parse_cursor(path: Path):
    """The CLI keeps one chat per store.db; the editor keeps every chat in one state.vscdb (returns a list)."""
    return parse_cursor_editor(path) if _cursor_editor(path) else _parse_cursor_store(path)


def parse_kiro(path: Path) -> ParseResult:
    if _kiro_workspace(path):
        return parse_kiro_workspace(path)
    if _kiro_ide(path):
        return parse_kiro_ide(path)
    return _parse_kiro_cli(path)


def _sdk_index(path: Path) -> Path:
    return path.parents[2] / "index.db"  # <workspace>/index.db beside <workspace>/agents/<id>/store.db


def parse_cursor_sdk(path: Path) -> ParseResult:
    """Cursor's SDK agents keep the CLI's store, but note its newest tree and folder in an index beside it."""
    folders: list[str] = []

    def find_root(agent_id: str) -> str | None:
        try:
            with closing(sqlite3.connect(f"{_sdk_index(path).resolve().as_uri()}?mode=ro", uri=True)) as con:
                row = con.execute("SELECT workspace_ref, latest_checkpoint_ref_json FROM agents WHERE agent_id = ?",
                                  (agent_id,)).fetchone()
            if not row:
                return None
            folders.append(row[0])
            return json.loads(row[1] or "{}").get("blobId")
        except (sqlite3.Error, ValueError):
            return None  # without the index the reader reports the store itself

    found = _parse_cursor_store(path, find_root)
    return replace(found, agent="cursor_sdk", cwd=found.cwd or next(iter(folders), None))


def _cursor_sdk_companions(path: Path) -> list[Path]:
    return [*_cursor_companions(path), _sdk_index(path)]


# One database holding every chat: only the file of this exact name, never a kept-back older copy.
_APP_DATABASES = {"kiro_cli_db": "data.sqlite3", "anythingllm": "anythingllm.db", "unsloth": "studio.db",
                  "omi_agent": "omi-agentd.sqlite3"}
_APP_FILES: dict[str, Callable[[Path], bool]] = {
    "perplexity": lambda p: p.suffix == ".jsonl" and p.name != "tasks.jsonl",
    "copilot": lambda p: p.name == "events.jsonl",
    "pi": lambda p: p.suffix == ".jsonl",
    "lmstudio": lambda p: p.name.endswith(".conversation.json"),
    "grok_bot": lambda p: p.suffix == ".jsonl",
    "cursor_sdk": lambda p: p.name == "store.db",
    **{agent: (lambda p, name=name: p.name == name) for agent, name in _APP_DATABASES.items()},
}


PARSERS = {
    "claude_code": parse_claude_code,
    "codex": parse_codex,
    "grok": parse_grok,
    "gemini": parse_gemini,
    "kiro": parse_kiro,
    "cursor": parse_cursor,
    "opencode": parse_opencode,
    "commandcode": parse_commandcode,
    "perplexity": parse_perplexity,
    "copilot": parse_copilot,
    "pi": parse_pi,
    "lmstudio": parse_lmstudio,
    "grok_bot": parse_grok_bot,
    "cursor_sdk": parse_cursor_sdk,
    "kiro_cli_db": parse_kiro_cli_db,
    "anythingllm": parse_anythingllm,
    "unsloth": parse_unsloth,
    "omi_agent": parse_omi_agent,
}
# gemini 3: any model step after a planner step is its tool output (was GENERIC only); conversation .db files.
# claude_code 4, codex 4, grok 3: tool classes for TaskCreate/TaskUpdate, shell_command, view_image and
# get_command_or_subagent_output (classes are set at parse time).
# codex 5: apply_patch file names stop at an escaped line break.
# cursor 4: a tool's failure is also read from the outcome Cursor notes beside the message.
# claude_code 5, cursor 3: compact summaries and "[Request interrupted by user…]" lines are injected, not human.
PARSER_VERSION = {"claude_code": 5, "codex": 5, "grok": 3, "gemini": 3, "kiro": 2, "cursor": 4, "opencode": 1,
                  "commandcode": 1, **dict.fromkeys(_APP_FILES, 1)}


def _peek_native_id(agent: str, path: Path) -> str:
    """First native id in a JSONL file. Claude Code and Codex only; everyone else uses the stem."""
    try:
        with path.open(encoding="utf-8", errors="replace") as fh:
            for line in fh:
                raw = line.strip()
                if not raw:
                    continue
                try:
                    obj = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue
                if agent == "claude_code":
                    sid = obj.get("sessionId")
                    if isinstance(sid, str) and sid:
                        return sid
                elif agent == "codex" and obj.get("type") == "session_meta":
                    payload = obj.get("payload")
                    if isinstance(payload, dict) and isinstance(payload.get("id"), str) and payload.get("id"):
                        return payload["id"]
    except OSError:
        pass
    return path.stem


def _every_file(path: Path) -> bool:
    return True


def _no_companions(path: Path) -> list[Path]:
    return []


def _claude_native_id(path: Path) -> str:
    return _peek_native_id("claude_code", path)


def _codex_native_id(path: Path) -> str:
    return _peek_native_id("codex", path)


def _grok_session(path: Path) -> bool:
    return path.name == "chat_history.jsonl"


def _grok_native_id(path: Path) -> str:
    return path.parent.name


def _grok_companions(path: Path) -> list[Path]:
    parent = path.parent
    return [parent / "events.jsonl", parent / "summary.json"]


# Antigravity keeps the same layout under each folder; the first one holding a conversation wins.
_GEMINI_FOLDERS = ("", "antigravity-ide", "antigravity", "antigravity-backup")


def _nonempty(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _gemini_session(path: Path) -> bool:
    # Antigravity sometimes leaves an empty transcript; the conversation database then holds the session.
    if path.name == "transcript_full.jsonl":
        return _nonempty(path)
    if path.suffix != ".db" or path.parent.name != "conversations":
        return False
    # The readable transcript, when there is one, is the session; otherwise the conversation database.
    folder = path.parent.parent
    root = folder.parent if folder.name in _GEMINI_FOLDERS[1:] else folder
    homes = [root / name if name else root for name in _GEMINI_FOLDERS]
    if any(_nonempty(home / "brain" / path.stem / ".system_generated/logs/transcript_full.jsonl") for home in homes):
        return False
    for home in homes:
        if (home / "conversations" / path.name).is_file():
            return home == folder
    return True


def _gemini_native_id(path: Path) -> str:
    for parent in path.parents:
        if parent.parent.name == "brain":
            return parent.name
    return path.stem


def _kiro_session(path: Path) -> bool:
    if _kiro_workspace(path) or _kiro_ide(path):
        return True
    if path.suffix != ".jsonl" or path.parent.name != "cli":
        return False
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _kiro_native_id(path: Path) -> str:
    if path.name == "messages.jsonl":
        return path.parent.name
    return path.stem


def _kiro_companions(path: Path) -> list[Path]:
    if path.name == "messages.jsonl":
        return [path.with_name("session.json")]
    if _kiro_workspace(path) or _kiro_ide(path):
        return []
    return [path.with_suffix(".json")]


def _commandcode_session(path: Path) -> bool:
    """A project's session file; `.checkpoints.jsonl` beside it and the prompt history are not sessions."""
    return "projects" in path.parts and path.suffix == ".jsonl" and not path.name.endswith(".checkpoints.jsonl")


def _cursor_session(path: Path) -> bool:
    return path.name == "store.db" or _cursor_editor(path)


def _cursor_native_id(path: Path) -> str:
    return "editor" if _cursor_editor(path) else path.parent.name


def _cursor_companions(path: Path) -> list[Path]:
    sides = [path.with_name(path.name + "-wal"), path.with_name(path.name + "-shm")]
    if _cursor_editor(path):  # each chat's folder comes from its workspace
        sides += sorted((path.parent.parent / "workspaceStorage").glob("*/workspace.json"))
    return sides


def _opencode_session(path: Path) -> bool:
    return path.name == "opencode.db"


def _opencode_native_id(path: Path) -> str:
    return "opencode"  # one db holds every session; each gets its own id from the db


def _gemini_companions(path: Path) -> list[Path]:
    if path.suffix != ".db":
        return []
    return [path.with_name(path.name + "-wal"), path.with_name(path.name + "-shm")]


# Missing agents keep the historical defaults: every file, peek-or-stem id, no companions.
SESSION_FILE: dict[str, Callable[[Path], bool]] = {
    "claude_code": _every_file,
    "codex": _every_file,
    "grok": _grok_session,
    "gemini": _gemini_session,
    "kiro": _kiro_session,
    "cursor": _cursor_session,
    "opencode": _opencode_session,
    "commandcode": _commandcode_session,
    **_APP_FILES,
}
NATIVE_ID: dict[str, Callable[[Path], str]] = {
    "claude_code": _claude_native_id,
    "codex": _codex_native_id,
    "grok": _grok_native_id,
    "gemini": _gemini_native_id,
    "kiro": _kiro_native_id,
    "cursor": _cursor_native_id,
    "opencode": _opencode_native_id,
    "copilot": lambda p: p.parent.name,
    "cursor_sdk": lambda p: p.parent.name,
    **{agent: (lambda p, name=name: name) for agent, name in _APP_DATABASES.items()},
}
COMPANIONS: dict[str, Callable[[Path], list[Path]]] = {
    "claude_code": _no_companions,
    "codex": _no_companions,
    "grok": _grok_companions,
    "gemini": _gemini_companions,
    "kiro": _kiro_companions,
    "cursor": _cursor_companions,
    "cursor_sdk": _cursor_sdk_companions,
}


def session_file(agent: str, path: Path) -> bool:
    fn = SESSION_FILE.get(agent)
    return True if fn is None else bool(fn(path))


def native_id(agent: str, path: Path) -> str:
    fn = NATIVE_ID.get(agent)
    if fn is None:
        return _peek_native_id(agent, path)
    found = fn(path)
    return found if isinstance(found, str) and found else path.stem


def companions(agent: str, path: Path) -> list[Path]:
    """Sibling files that exist. The entry file itself is never included."""
    fn = COMPANIONS.get(agent)
    if fn is None:
        return []
    found: list[Path] = []
    try:
        own = path.resolve()
    except OSError:
        own = path
    for item in fn(path):
        try:
            if item.is_file() and item.resolve() != own:
                found.append(item)
        except OSError:
            continue
    return found


__all__ = [
    "COMPANIONS",
    "NATIVE_ID",
    "PARSER_VERSION",
    "PARSERS",
    "SESSION_FILE",
    "ParseResult",
    "ToolCall",
    "Turn",
    "companions",
    "key_arg",
    "native_id",
    "parse_claude_code",
    "parse_codex",
    "parse_cursor",
    "parse_cursor_editor",
    "parse_gemini",
    "parse_grok",
    "parse_kiro",
    "parse_kiro_ide",
    "parse_kiro_workspace",
    "session_file",
    "tool_class",
]
