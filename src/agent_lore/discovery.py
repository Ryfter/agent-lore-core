"""Find chat histories that nothing collects, so a new tool is noticed before its history is pruned or lost.

Looks in home dot-folders and app-data folders for files shaped like chats: JSON with a user or assistant role,
or a database with a messages-like table. Only folder names and file counts leave here, never file contents.
"""
from __future__ import annotations
import fnmatch
import os
import re
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

from agent_lore.sources import SOURCES, discover

_SKIP_DIRS = {
    "node_modules", "__pycache__", ".git", ".venv", "venv", "site-packages", "cache", "caches", "code cache", "gpucache",
    "extensions", "plugins", "skills", "skills-cursor", "marketplaces", "worktrees", "snapshots", "file-history", "logs",
    "log", "tmp", "temp", "binaries", "versions", "dist", "build", "vendor_imports", "models", "blobs",
}
_SKIP_HOME = {".Trash", ".agent-trash", ".cache", ".npm", ".cargo", ".rustup", ".local", ".config", ".docker"}
# Looked at and deliberately left: copies of what is collected elsewhere. Matched on the path below home.
_IGNORE = (
    "*/.system_generated/logs/chunks/*",  # pieces of the transcript beside them
    ".claude/projects/*",                 # anything there that is not a .jsonl session
    ".gemini/antigravity*/brain/*",
    ".codex/*.sqlite", ".codex/sqlite/*",  # indexes of the sessions that are collected
    ".gemini/antigravity*/code_tracker/*",  # snapshots of project files
    "*/Cursor/User/globalStorage/conversation-search.db", "*/Cursor/molten/*",  # search indexes
    "*/projecth/status/*",             # which sessions are running, no chat
    "*/infinitary/work/standby/*",          # its own spare copy of the task database
    ".llm-bench-local/*",                  # benchmark data, not a tool's history
    "*/Omi/users/*/omi.db",                # records real-life talk, other people included: not to be collected
)
_CHAT = re.compile(rb'"(?:role|type)"\s*:\s*"(?:user|assistant)(?:_message|\.message)?"')
_WORDS = re.compile(r"(?i)session|conversation|chat|history|transcript|thread|message")
_TABLES = re.compile(r"(?i)message|conversation|chat_|_chat|^turns?$|thread")
_DATABASES = (".db", ".sqlite", ".sqlite3", ".vscdb")
_MAX_ENTRIES = 300_000  # a runaway folder must not stall the nightly run
_MAX_TRIES = 40         # files opened per folder before deciding it holds no chats


def _roots(home: Path) -> list[Path]:
    found = [p for p in sorted(home.iterdir()) if p.name.startswith(".") and p.name not in _SKIP_HOME]
    bases = [home / ".config", home / ".local" / "share"]
    if sys.platform == "darwin":
        bases.append(home / "Library" / "Application Support")
    elif sys.platform == "win32":
        bases += [home / "AppData" / "Roaming", home / "AppData" / "Local"]
    for base in bases:
        if base.is_dir():
            found += sorted(base.iterdir())
    return [p for p in found if p.is_dir() and not p.is_symlink() and p.name.lower() not in _SKIP_DIRS]


def _looks_like_chat(path: Path, rel: str) -> bool:
    try:
        if path.suffix in _DATABASES:
            with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=0.2)) as con:
                names = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
                return any(con.execute(f'SELECT 1 FROM "{n.replace(chr(34), "")}" LIMIT 1').fetchone() is not None
                           for n in names if _TABLES.search(n))  # an app that never chatted has empty tables
        if path.suffix == ".json" and not _WORDS.search(rel):
            return False
        with path.open("rb") as fh:
            return _CHAT.search(fh.read(65536)) is not None
    except (OSError, sqlite3.Error):
        return False


def scan(home: Path | None = None) -> list[dict]:
    """[{folder, files, example}] for chat-shaped files that no source collects. `folder` is below home."""
    home = home or Path.home()
    if not home.is_dir():
        return []
    collected: set[str] = set()
    for src in SOURCES:
        try:
            collected.update(os.path.normcase(str(path.resolve())) for path, _ in discover(src, home=home))
        except OSError:
            continue
    found: dict[str, dict] = {}
    tried: dict[str, int] = {}
    seen = 0
    for root in _roots(home):
        below = root.relative_to(home).parts
        for dirpath, dirs, names in os.walk(root):
            dirs[:] = sorted(d for d in dirs if d.lower() not in _SKIP_DIRS)
            seen += len(dirs) + len(names)
            if seen > _MAX_ENTRIES:
                return sorted(found.values(), key=lambda f: f["folder"])
            for name in sorted(names):
                path = Path(dirpath) / name
                if path.suffix not in (".jsonl", ".json", *_DATABASES) or path.is_symlink():
                    continue
                parts = path.relative_to(home).parts
                rel = "/".join(parts)
                if os.path.normcase(str(path.resolve())) in collected or any(fnmatch.fnmatch(rel, p) for p in _IGNORE):
                    continue
                # The tool's folder, and one level under it: ".perplexity/computer".
                depth = len(below) + 1
                folder = "/".join(parts[:min(depth, len(parts) - 1)])
                if folder not in found and tried.get(folder, 0) >= _MAX_TRIES:
                    continue
                tried[folder] = tried.get(folder, 0) + 1
                if not _looks_like_chat(path, rel):
                    continue
                entry = found.setdefault(folder, {"folder": folder, "files": 0, "example": rel})
                entry["files"] += 1
    return sorted(found.values(), key=lambda f: f["folder"])
