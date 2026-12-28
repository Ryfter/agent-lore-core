from __future__ import annotations
import fnmatch
import sys
from dataclasses import dataclass, field
from pathlib import Path

@dataclass(frozen=True)
class SourceDef:
    agent: str
    roots: dict[str, list[str]]
    include: list[str]
    exclude: list[str] = field(default_factory=list)
    # Prefix for collected paths, so a second source for the same agent can't collide with the first.
    subdir: str = ""
    # Live SQLite databases: collect copies them through the backup API (never a raw file copy),
    # then drops these tables (credentials and secrets) before anything reaches the raw archive.
    snapshot: bool = False
    drop_tables: tuple[str, ...] = ()
    # A database without this table is left alone: dropping tables from an unknown layout could drop the chats.
    require_table: str = ""

def _home_roots(*paths: str) -> dict[str, list[str]]:
    return {platform: list(paths) for platform in ("darwin", "win32", "linux")}

def _app_roots(app: str, *subpaths: str) -> dict[str, list[str]]:
    """VS Code-style editor storage (Cursor, Kiro): per-user app data, which differs by OS."""
    bases = {
        "darwin": f"~/Library/Application Support/{app}/User",
        "win32": f"~/AppData/Roaming/{app}/User",
        "linux": f"~/.config/{app}/User",
    }
    return {platform: [f"{base}/{sub}" for sub in subpaths] for platform, base in bases.items()}

# Antigravity keeps the same layout under each of its folders (CLI, IDE, older builds, backup).
_GEMINI_INCLUDE = [
    "brain/*/.system_generated/logs/transcript*.jsonl",
    "brain/*/.system_generated/messages/*.json",
    "brain/*/*.md",
    "brain/*/*.json",
    "brain/*/*.resolved*",
    "history.jsonl",
    "conversations/*.pb",
    "conversations/*.db",
    "conversations/*.db-wal",
    "conversations/*.db-shm",
    "conversation_summaries.db",
    "conversation_summaries.db-wal",
    "conversation_summaries.db-shm",
    "annotations/*.pbtxt",
    "implicit/*.pb",
]
_GEMINI_EXCLUDE = [
    "**/chunks/**", "**/*.lock", "**/bin/**", "**/builtin/**", "**/cache/**", "**/.tempmediaStorage/**",
    "**/browser_recordings/**", "**/click_feedback/**", "**/.git/**",
]

OPENCODE_DROP_TABLES = (
    "account", "account_state", "control_account", "credential", "session_share",
    "permission", "event", "event_sequence",
)

SOURCES = [
    SourceDef("claude_code", _home_roots("~/.claude/projects"), ["**/*.jsonl"]),
    SourceDef("codex", _home_roots("~/.codex/sessions", "~/.codex/archived_sessions"), ["**/*.jsonl"]),
    SourceDef("gemini", _home_roots("~/.gemini/antigravity-cli"), _GEMINI_INCLUDE, _GEMINI_EXCLUDE),
    # The IDE and older builds (Windows has all three). Paths are prefixed with the folder name.
    SourceDef(
        "gemini",
        _home_roots("~/.gemini/antigravity", "~/.gemini/antigravity-ide", "~/.gemini/antigravity-backup"),
        _GEMINI_INCLUDE,
        _GEMINI_EXCLUDE,
    ),
    SourceDef(
        "grok",
        _home_roots("~/.grok"),
        [
            "sessions/**/*.json",
            "sessions/**/*.jsonl",
            "sessions/**/*.log",
            "sessions/**/*.txt",
            "active_sessions.json",
        ],
        ["**/downloads/**", "**/marketplace-cache/**", "**/web_fetch/**", "**/*.lock"],
    ),
    SourceDef(
        "kiro",
        _home_roots("~/.kiro"),
        ["sessions/**/*.json", "sessions/**/*.jsonl", "session-index/**/*.jsonl"],
        # snapshots/ holds copies of project files, not conversation.
        ["crew/**", "extensions/**", "**/*.lock", "**/snapshots/**"],
    ),
    # The Kiro editor's chats (.chat, execution logs, workspace sessions); the vector index is not conversation.
    SourceDef(
        "kiro",
        _app_roots("Kiro", "globalStorage/kiro.kiroagent"),
        ["**/*"],
        ["index/**", ".migrations/**", "dev_data/**", "**/*.lock"],
        subdir="ide",
    ),
    # .db-wal and .db-shm ride with the .db. A copy taken while Cursor is open is inconsistent without them.
    SourceDef(
        "cursor",
        _home_roots("~/.cursor"),
        [
            "chats/**/*.db",
            "chats/**/*.db-wal",
            "chats/**/*.db-shm",
            "chats/**/*.json",
            "projects/**/agent-transcripts/**/*.jsonl",
            "acp-sessions/**/*.json",
        ],
        [
            "**/extensions/**",
            "**/plugins/**",
            "**/node_modules/**",
            "**/canvases/**",
            "**/terminals/**",
            "**/agent-tools/**",
            "**/*.lock",
        ],
    ),
    # OpenCode keeps everything in one SQLite DB (WAL mode). It also holds login tokens and share secrets,
    # and the raw archive is unscrubbed, so dropping those tables is the only defence: never copy the file as-is.
    # auth.json sits beside it and is not in `include`. -wal/-shm are read by the backup API, not collected.
    SourceDef(
        "opencode",
        _home_roots("~/.local/share/opencode"),
        ["opencode.db"],
        snapshot=True,
        drop_tables=OPENCODE_DROP_TABLES,
    ),
    # The Cursor editor (not the CLI) keeps every chat in globalStorage/state.vscdb;
    # workspaceStorage maps each workspace to its chats. -wal/-shm ride with the db.
    SourceDef(
        "cursor",
        _app_roots("Cursor", "globalStorage", "workspaceStorage"),
        ["state.vscdb", "*/state.vscdb"],
        subdir="ide",
        snapshot=True,
        require_table="cursorDiskKV",
        drop_tables=("ItemTable",),  # editor settings, including sign-in state; chats are not in it
    ),
    SourceDef("cursor", _app_roots("Cursor", "globalStorage", "workspaceStorage"), ["*/workspace.json"], subdir="ide"),
    # Found by the 2026-12-27 coverage audit. Backed up so nothing is lost; only commandcode has a parser.
    # Each include names the chat files only: these folders also hold sign-in files.
    SourceDef(
        "commandcode",
        _home_roots("~/.commandcode"),
        ["projects/**/*.jsonl", "history.jsonl"],
        ["projects/private-var-folders-*/**", "projects/*appdata-local-temp*/**"],  # throwaway test runs
    ),
    SourceDef("copilot", _home_roots("~/.copilot"),
              ["session-state/**/events.jsonl", "history-session-state/*.json"]),
    SourceDef("muse", _home_roots("~/.local/share/muse"), ["sessions/**/session.jsonl"]),
    SourceDef("pi", _home_roots("~/.pi"), ["agent/sessions/**/*.jsonl"]),
    # Claude Code run under another config folder (the Infinitary app keeps one per account). Same format.
    SourceDef("claude_code", _home_roots("~/.claude-infinitary-*"), ["projects/**/*.jsonl"], subdir="infinitary"),
]

def _excluded(rel: Path, excludes: list[str]) -> bool:
    s = rel.as_posix()
    return any(fnmatch.fnmatch(s, x) or fnmatch.fnmatch("/" + s, x) or fnmatch.fnmatch(s, x.removeprefix("**/")) for x in excludes)

def _expand(pattern: str, home: Path | None) -> Path:
    if home is not None and (pattern == "~" or pattern.startswith("~/") or pattern.startswith("~\\")):
        rest = pattern[2:] if len(pattern) > 1 else ""
        return home / rest if rest else home
    return Path(pattern).expanduser()

def discover(src: SourceDef, home: Path | None = None) -> list[tuple[Path, Path]]:
    roots = src.roots.get(sys.platform, [])
    # A root ending in a wildcard is every folder that matches. Several folders: keep each one's name in the path.
    multi = len(roots) > 1 or any("*" in root for root in roots)
    bases: list[Path] = []
    for root in roots:
        path = _expand(root, home)
        bases += sorted(path.parent.glob(path.name)) if "*" in path.name else [path]
    found: list[tuple[Path, Path]] = []
    seen: set[Path] = set()
    for base in bases:
        if not base.is_dir():
            continue
        for pattern in src.include:
            for path in base.glob(pattern):
                if not path.is_file():
                    continue
                rel_within = path.relative_to(base)
                if _excluded(rel_within, src.exclude):
                    continue
                key = path.resolve()
                if not key.is_relative_to(base.resolve()):
                    continue  # a link pointing outside the agent's folder (e.g. at a private key)
                if key in seen:
                    continue
                seen.add(key)
                rel = Path(base.name) / rel_within if multi else rel_within
                if src.subdir:
                    rel = Path(src.subdir) / rel
                found.append((path, rel))
    return found
