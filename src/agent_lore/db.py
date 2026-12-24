from __future__ import annotations
from pathlib import Path

import duckdb

from agent_lore.config import Config

_STATEMENTS = [
    """
    CREATE TABLE IF NOT EXISTS files(
        raw_path TEXT PRIMARY KEY,
        machine TEXT,
        agent TEXT,
        sha256 TEXT,
        parser_version INT,
        ingested_at TIMESTAMPTZ
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS sessions(
        sid TEXT PRIMARY KEY,
        agent TEXT,
        machine TEXT,
        native_id TEXT,
        project TEXT,
        worktree TEXT,
        cwd TEXT,
        git_branch TEXT,
        started_at TEXT,
        ended_at TEXT,
        n_turns INT,
        tokens_in BIGINT,
        tokens_out BIGINT,
        raw_path TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS turns(
        sid TEXT,
        seq INT,
        native_id TEXT,
        ts TEXT,
        role TEXT,
        user_kind TEXT,
        is_subagent BOOLEAN,
        text TEXT,
        reasoning TEXT,
        tokens_in BIGINT,
        tokens_out BIGINT,
        tokens_cache BIGINT,
        model TEXT,
        raw_json TEXT,
        PRIMARY KEY(sid, seq)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS tool_calls(
        sid TEXT,
        call_id TEXT,
        turn_seq INT,
        seq INT,
        tool_name TEXT,
        tool_class TEXT,
        key_arg TEXT,
        input_json TEXT,
        result_text TEXT,
        is_error BOOLEAN,
        error_text TEXT,
        PRIMARY KEY(sid, call_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS flags(
        flag_id TEXT PRIMARY KEY,
        rule TEXT,
        sid TEXT,
        turn_from INT,
        turn_to INT,
        severity INT,
        evidence TEXT,
        created_at TIMESTAMPTZ
    )
    """,
    # What was in force when a week's chats were collected (rules, settings, hooks, repo HEADs). Hashes and
    # paths only; `manifest` is the JSON from raw/<machine>/_context/<iso_week>.json.
    """
    CREATE TABLE IF NOT EXISTS context_snapshots(
        machine TEXT,
        iso_week TEXT,
        collected_at TEXT,
        os TEXT,
        n_repos INT,
        n_files INT,
        n_present INT,
        manifest TEXT,
        sha256 TEXT,
        raw_path TEXT,
        loaded_at TIMESTAMPTZ,
        PRIMARY KEY(machine, iso_week)
    )
    """,
    # One row per session per local day. summary is JSON: the four diary fields, {"one_shot"}, or {"failed"}.
    """
    CREATE TABLE IF NOT EXISTS diary(
        sid TEXT,
        day TEXT,
        agent TEXT,
        machine TEXT,
        native_id TEXT,
        raw_path TEXT,
        input_hash TEXT,
        model TEXT,
        summary TEXT,
        first_at TEXT,
        last_at TEXT,
        written_at TIMESTAMPTZ,
        PRIMARY KEY(sid, day)
    )
    """,
]

def db_path(cfg: Config) -> Path:
    return cfg.data_dir / "lore.duckdb"

def connect(cfg: Config) -> duckdb.DuckDBPyConnection:
    path = db_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    for statement in _STATEMENTS:
        con.execute(statement)
    # Existing lore.duckdb files were created before user_kind existed.
    con.execute("ALTER TABLE turns ADD COLUMN IF NOT EXISTS user_kind TEXT")
    # The session's cwd and whether exclude_cwds dropped it, so a config change is applied without re-parsing.
    con.execute("ALTER TABLE files ADD COLUMN IF NOT EXISTS cwd TEXT")
    con.execute("ALTER TABLE files ADD COLUMN IF NOT EXISTS excluded BOOLEAN DEFAULT FALSE")
    # A file holding many sessions (Cursor's editor db) has no single cwd. It records the exclude_cwds it was
    # written under instead, and is re-parsed when they change.
    con.execute("ALTER TABLE files ADD COLUMN IF NOT EXISTS exclude_sig TEXT")
    con.execute("ALTER TABLE files ADD COLUMN IF NOT EXISTS scrub_version INT")
    return con
