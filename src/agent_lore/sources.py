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
    # The safer form, for a database whose other tables hold sign-ins: copy these tables and drop every other one.
    keep_tables: tuple[str, ...] = ()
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

def _app_data(app: str) -> dict[str, list[str]]:
    return {"darwin": [f"~/Library/Application Support/{app}"], "win32": [f"~/AppData/Roaming/{app}"],
            "linux": [f"~/.config/{app}"]}


def _infinitary() -> dict[str, list[str]]:
    return _app_data("infinitary")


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
    SourceDef("perplexity", _home_roots("~/.perplexity/computer"),
              ["runtime/*/transcripts/*.jsonl", "runtime/*/tasks.jsonl"]),
    # Cursor's agent SDK (used by apps that drive Cursor) keeps its own chat stores.
    SourceDef("cursor_sdk", _home_roots("~/.cursor"), ["projects/*/sdk-agent-store/**/*.db"], snapshot=True),
    SourceDef("lmstudio", _home_roots("~/.lmstudio"), ["conversations/**/*.json"]),
    SourceDef("unsloth", _home_roots("~/.unsloth/studio"), ["studio.db"], snapshot=True,
              keep_tables=("chat_threads", "chat_messages")),
    SourceDef(
        "t3",
        _home_roots("~/.t3/userdata"),
        ["state*.sqlite"],
        snapshot=True,
        keep_tables=(
            "projection_projects", "orchestration_v2_projection_threads", "orchestration_v2_projection_messages",
            "orchestration_v2_projection_turn_items", "orchestration_v2_projection_runs",
            "projection_threads", "projection_thread_messages", "projection_thread_activities", "projection_turns",
        ),
    ),
    SourceDef(
        "kiro_cli_db",
        {"darwin": ["~/Library/Application Support/kiro-cli"], "linux": ["~/.local/share/kiro-cli"],
         "win32": ["~/AppData/Local/Kiro-Cli", "~/AppData/Roaming/kiro-cli"]},
        ["data.sqlite3"], snapshot=True, keep_tables=("conversations_v2",),
    ),
    SourceDef("copilot", _home_roots("~/.copilot"), ["session-store.db"], subdir="store", snapshot=True,
              keep_tables=("sessions", "turns", "session_files")),
    SourceDef(
        "vscode",
        {platform: [root for app in ("Code", "Code - Insiders") for root in _app_roots(app, "")[platform]]
                   + ["~/.vscode-server/data/User"] for platform in ("darwin", "win32", "linux")},
        ["workspaceStorage/*/chatSessions/*", "globalStorage/emptyWindowChatSessions/*"],
    ),
    SourceDef("vscode", _app_roots("Code", "globalStorage"), ["agent-host.db"], subdir="host", snapshot=True,
              keep_tables=("chats_v2",)),
    SourceDef("vscode", _home_roots("~/.vscode-server/data/User/globalStorage"), ["agent-host.db"], subdir="server",
              snapshot=True, keep_tables=("chats_v2",)),
    # Antigravity run by T3 Code keeps its history under T3's folder, one per account.
    SourceDef("gemini", _home_roots("~/.t3/userdata/providers/antigravity/*/antigravity-acp"),
              _GEMINI_INCLUDE, _GEMINI_EXCLUDE, subdir="t3"),
    # The Infinitary app's own sessions (Claude Code format) and task database.
    SourceDef("claude_code", _infinitary(), ["crewmates/*/sessions/*.jsonl", "firstmate/claude/*.jsonl"],
              ["**/*.served.jsonl"], subdir="infinitary-app"),
    SourceDef("infinitary_served", _infinitary(), ["crewmates/*/sessions/*.served.jsonl"]),
    SourceDef("infinitary_db", _infinitary(), ["firstmate.db"], snapshot=True,
              keep_tables=("tasks", "cards", "task_events", "activity_events", "captain_asks")),
    SourceDef("octoally", _home_roots("~/.octoally-pro"), ["octoally-pro.db"], snapshot=True,
              keep_tables=("sessions", "events", "feature_run", "feature_run_message", "execution_plans",
                           "project_tasks")),
    # Omi's agent chats only. Its other database records real-life talk, which is not collected.
    SourceDef("omi_agent", _app_data("Omi/AgentRuntime"), ["*/omi-agentd.sqlite3"], snapshot=True,
              keep_tables=("sessions", "surface_conversations", "conversation_turns")),
    SourceDef("strata", _home_roots("~/.strata/data"),
              ["chats/*.json", "agent/home/sessions/**/*.zstd",
               "agent/home/storages/session_projcache/sessions/*.json"]),
    SourceDef("grok_bot", _home_roots("~/.grok/agent-host-daemon"), ["projects/*/agent-transcripts/**/*.jsonl"]),
    SourceDef("anythingllm", _app_data("anythingllm-desktop/storage"), ["anythingllm.db"], snapshot=True,
              keep_tables=("workspaces", "workspace_threads", "workspace_chats")),
    # Antigravity run by the Infinitary app, one folder per account.
    SourceDef("gemini", _app_data("infinitary/work/accounts/google-antigravity/*/home/.gemini/antigravity-cli"),
              _GEMINI_INCLUDE, _GEMINI_EXCLUDE, subdir="infinitary"),
    # Every prompt typed, kept by the CLI apart from the sessions: it outlives a session file that was deleted.
    SourceDef("prompt_history", _home_roots("~/.claude", "~/.codex"), ["history.jsonl"]),
]

def _excluded(rel: Path, excludes: list[str]) -> bool:
    s = rel.as_posix()
    return any(fnmatch.fnmatch(s, x) or fnmatch.fnmatch("/" + s, x) or fnmatch.fnmatch(s, x.removeprefix("**/")) for x in excludes)

def lmstudio_home(home: Path | None = None) -> Path:
    """LM Studio's folder can live elsewhere, and then a pointer file in the home folder says where."""
    home = home or Path.home()
    pointer = home / ".lmstudio-home-pointer"
    moved = pointer.read_text(encoding="utf-8-sig", errors="replace").strip() if pointer.is_file() else ""
    return Path(moved) if moved else home / ".lmstudio"


def _expand(pattern: str, home: Path | None) -> Path:
    if pattern == "~/.lmstudio":
        return lmstudio_home(home)
    if home is not None and (pattern == "~" or pattern.startswith("~/") or pattern.startswith("~\\")):
        rest = pattern[2:] if len(pattern) > 1 else ""
        return home / rest if rest else home
    return Path(pattern).expanduser()

def discover(src: SourceDef, home: Path | None = None) -> list[tuple[Path, Path]]:
    roots = src.roots.get(sys.platform, [])
    # A wildcard in a root is every folder that matches, and the matched part stays in the collected path.
    multi = len(roots) > 1 or any("*" in root for root in roots)
    bases: list[tuple[Path, str]] = []  # (folder, its name in collected paths)
    for root in roots:
        path = _expand(root, home)
        first = next((i for i, part in enumerate(path.parts) if "*" in part), None)
        if first is None:
            bases.append((path, path.name))
            continue
        fixed = Path(*path.parts[:first])
        bases += [(match, match.relative_to(fixed).as_posix())
                  for match in sorted(fixed.glob("/".join(path.parts[first:])))]
    found: list[tuple[Path, Path]] = []
    seen: set[Path] = set()
    for base, label in bases:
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
                rel = Path(label) / rel_within if multi else rel_within
                if src.subdir:
                    rel = Path(src.subdir) / rel
                found.append((path, rel))
    return found
