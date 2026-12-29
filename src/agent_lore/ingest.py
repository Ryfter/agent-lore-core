from __future__ import annotations
import hashlib
import json
import os
import warnings
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import duckdb

from agent_lore.collect import is_temp, state_db
from agent_lore.config import Config
from agent_lore.db import connect
from agent_lore.scrub import VERSION as SCRUB_VERSION, scrub_json
from agent_lore.parsers import PARSERS, PARSER_VERSION, ParseResult, companions, native_id, session_file
from agent_lore.projects import excluded_cwd, normalize_project

_KEYS = ("files", "sessions", "turns", "tool_calls", "bad_lines", "skipped", "excluded", "pruned", "context_snapshots", "errors")

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def _scrub(value: str | None) -> str | None:
    """Any stored field may be, or hold, JSON: a pasted config, a tool result, the raw record."""
    return None if value is None else scrub_json(value)

def _total(values: list[int | None]) -> int | None:
    nums = [v for v in values if v is not None]
    return sum(nums) if nums else None

def _digest(agent: str, path: Path) -> str:
    """Hash the entry file. With companions, hash those contents in too.

    No companions means the plain file hash, so Claude Code and Codex skip on a second run.
    """
    extra = companions(agent, path)
    if not extra:
        return _sha256(path)
    digest = hashlib.sha256()
    for item in [path, *sorted(extra, key=lambda p: p.as_posix())]:
        digest.update(_sha256(item).encode())
    return digest.hexdigest()

@dataclass
class _Item:
    machine: str
    agent: str
    path: Path
    native_id: str
    sid: str

def _missing_entry(agent: str, path: Path, size: object) -> bool:
    """A missing collected file counts only when it would have been a session.

    Kiro's hook stats the file, so a deleted cli jsonl would otherwise look like a non-entry.
    The size stored at collect time is what decides.
    """
    if agent == "kiro":
        try:
            nbytes = int(size) if size is not None else 0
        except (TypeError, ValueError):
            nbytes = 0
        return path.suffix == ".jsonl" and path.parent.name == "cli" and nbytes > 0
    return session_file(agent, path)


def _items(cfg: Config) -> tuple[list[_Item], list[str]]:
    """The session files to read, and the raw paths of collected ones that are gone."""
    state = state_db(cfg)
    scon = duckdb.connect(str(state), read_only=True)
    try:
        # Every machine: the archive host also holds other machines' files, registered by `unpack`.
        rows = scon.execute("SELECT machine, agent, raw_path, size FROM collected").fetchall()
    finally:
        scon.close()

    grouped: dict[tuple[str, str, str], list[Path]] = defaultdict(list)
    missing: list[str] = []
    for machine, agent, raw_path, size in rows:
        if agent not in PARSERS:
            continue
        path = Path(raw_path)
        if not path.is_file():
            if _missing_entry(agent, path, size):
                missing.append(raw_path)
            continue
        if not session_file(agent, path):
            continue
        native = native_id(agent, path)
        grouped[(machine, agent, native)].append(path)

    items: list[_Item] = []
    used: set[str] = set()
    for (machine, agent, native), paths in grouped.items():
        for path in sorted(paths, key=lambda p: p.as_posix()):
            # Sidechain files share the parent session id. A plain sid would replace the main session.
            base = f"{agent}:{machine}:{native}"
            sid = base if len(paths) == 1 or path.stem == native else f"{base}:{path.stem}"
            if sid in used:
                sid = f"{sid}#{path.stem}"
            used.add(sid)
            items.append(_Item(machine=machine, agent=agent, path=path, native_id=native, sid=sid))
    return items, missing

def _delete_sid(con: duckdb.DuckDBPyConnection, sid: str) -> None:
    # Flags point at turn numbers, which a re-parse can renumber; they are derived, so drop them too.
    con.execute("DELETE FROM flags WHERE sid = ?", [sid])
    con.execute("DELETE FROM tool_calls WHERE sid = ?", [sid])
    con.execute("DELETE FROM turns WHERE sid = ?", [sid])
    con.execute("DELETE FROM sessions WHERE sid = ?", [sid])

def _drop_raw(con: duckdb.DuckDBPyConnection, raw: str) -> None:
    for (sid,) in con.execute("SELECT sid FROM sessions WHERE raw_path = ?", [raw]).fetchall():
        _delete_sid(con, sid)

_STORED_TEXT = (
    ("turns", {"text": _scrub, "reasoning": _scrub, "raw_json": _scrub}),
    ("tool_calls", {"key_arg": _scrub, "input_json": _scrub, "result_text": _scrub, "error_text": _scrub}),
)


def _rescrub_stored(con: duckdb.DuckDBPyConnection) -> None:
    """Clean rows stored under older scrub patterns that this run could not re-read, where they are. Never delete
    them: when the raw file is gone, the database is the only copy. A file still on disk keeps its old version, so a
    later run reads it again."""
    stale = con.execute("SELECT raw_path FROM files WHERE scrub_version IS DISTINCT FROM ?", [SCRUB_VERSION]).fetchall()
    for (raw,) in stale:
        con.execute("BEGIN TRANSACTION")
        try:
            for table, columns in _STORED_TEXT:
                names = ", ".join(columns)
                rows = con.execute(f"SELECT t.rowid, {names} FROM {table} t JOIN sessions s ON s.sid = t.sid "
                                   "WHERE s.raw_path = ?", [raw]).fetchall()
                for rowid, *values in rows:
                    clean = [fn(value) for fn, value in zip(columns.values(), values, strict=True)]
                    if clean != values:
                        sets = ", ".join(f"{name} = ?" for name in columns)
                        con.execute(f"UPDATE {table} SET {sets} WHERE rowid = ?", [*clean, rowid])
            if not Path(raw).is_file():
                con.execute("UPDATE files SET scrub_version = ? WHERE raw_path = ?", [SCRUB_VERSION, raw])
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise


# Text written from the chats by later stages. None of it is re-made from the raw files.
_DERIVED_TEXT = (("diary", "summary"), ("incidents", "root_cause"), ("judge_failures", "last_error"),
                 ("pattern_summaries", "summary"))


def _rescrub_derived(con: duckdb.DuckDBPyConnection) -> None:
    """After a scrubber change, clean what the judge, merge and diary stages stored. Once per version."""
    con.execute("CREATE TABLE IF NOT EXISTS derived_scrub (version INT)")
    if con.execute("SELECT max(version) FROM derived_scrub").fetchone()[0] == SCRUB_VERSION:
        return
    tables = {row[0] for row in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
    con.execute("BEGIN TRANSACTION")
    try:
        for table, column in _DERIVED_TEXT:
            if table not in tables:
                continue
            for rowid, value in con.execute(f"SELECT rowid, {column} FROM {table}").fetchall():
                clean = _scrub(value)
                if clean != value:
                    con.execute(f"UPDATE {table} SET {column} = ? WHERE rowid = ?", [clean, rowid])
        con.execute("DELETE FROM derived_scrub")
        con.execute("INSERT INTO derived_scrub VALUES (?)", [SCRUB_VERSION])
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise


def _exclude(con: duckdb.DuckDBPyConnection, item: _Item, cwd: str | None, digest: str, version: int) -> None:
    """Drop the file's sessions but remember it, with its cwd, so later runs skip it without parsing."""
    raw = str(item.path)
    con.execute("BEGIN TRANSACTION")
    try:
        _drop_raw(con, raw)
        con.execute("DELETE FROM files WHERE raw_path = ?", [raw])
        con.execute(
            """
            INSERT INTO files (raw_path, machine, agent, sha256, parser_version, ingested_at, cwd, excluded, scrub_version)
            VALUES (?, ?, ?, ?, ?, ?, ?, TRUE, ?)
            """,
            [raw, item.machine, item.agent, digest, version, datetime.now(timezone.utc), cwd, SCRUB_VERSION],
        )
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise

def _exclude_sig(patterns: tuple[str, ...]) -> str:
    return hashlib.sha256("\n".join(sorted(patterns)).encode()).hexdigest()

def _cut_short(con: duckdb.DuckDBPyConnection, raw: str, results: list[tuple[str, ParseResult]]) -> set[str]:
    """Sessions whose new parse is only the beginning of what is stored: an older copy of the file came back
    (restored from an archive, say). The stored session is the only full one, so it stays."""
    keep = set()
    for sid, result in results:
        stored = con.execute("SELECT t.role, t.ts FROM turns t JOIN sessions s ON s.sid = t.sid "
                             "WHERE t.sid = ? AND s.raw_path = ? ORDER BY t.seq", [sid, raw]).fetchall()
        new = [(t.role, t.ts) for t in sorted(result.turns, key=lambda t: t.seq)]
        if len(new) < len(stored) and stored[:len(new)] == new:
            keep.add(sid)
    return keep

def _write(
    con: duckdb.DuckDBPyConnection, cfg: Config, item: _Item, results: list[tuple[str, ParseResult]],
    digest: str, version: int, cwd: str | None, sig: str | None, keep: set[str],
) -> tuple[int, int]:
    """Replace the file's sessions with `results` (sid, parse) in one transaction."""
    raw = str(item.path)
    now = datetime.now(timezone.utc)
    con.execute("BEGIN TRANSACTION")
    try:
        for (sid,) in con.execute("SELECT sid FROM sessions WHERE raw_path = ?", [raw]).fetchall():
            if sid not in keep:
                _delete_sid(con, sid)
        n_turns = n_calls = 0
        for sid, result in results:
            if sid in keep:
                continue
            _delete_sid(con, sid)
            turns, calls = _insert(con, cfg, item, sid, result, raw)
            n_turns += turns
            n_calls += calls
        con.execute("DELETE FROM files WHERE raw_path = ?", [raw])
        con.execute(
            """
            INSERT INTO files (raw_path, machine, agent, sha256, parser_version, ingested_at, cwd, excluded, exclude_sig, scrub_version)
            VALUES (?, ?, ?, ?, ?, ?, ?, FALSE, ?, ?)
            """,
            # No scrub version while old turns are kept: they are scrubbed in place, and every run says so again.
            [raw, item.machine, item.agent, digest, version, now, cwd, sig, None if keep else SCRUB_VERSION],
        )
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return n_turns, n_calls

def _insert(con: duckdb.DuckDBPyConnection, cfg: Config, item: _Item, sid: str, result: ParseResult, raw: str) -> tuple[int, int]:
    project, worktree = normalize_project(result.cwd, cfg.dev_roots)
    con.execute(
        """
        INSERT INTO sessions (
            sid, agent, machine, native_id, project, worktree, cwd, git_branch,
            started_at, ended_at, n_turns, tokens_in, tokens_out, raw_path
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            sid, item.agent, item.machine, result.session_id, project, worktree,
            result.cwd, result.git_branch, result.started_at, result.ended_at, len(result.turns),
            _total([t.tokens_in for t in result.turns]),
            _total([t.tokens_out for t in result.turns]),
            raw,
        ],
    )
    if result.turns:
        con.executemany(
            """
            INSERT INTO turns (
                sid, seq, native_id, ts, role, user_kind, is_subagent, text, reasoning,
                tokens_in, tokens_out, tokens_cache, model, raw_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                [
                    sid, t.seq, t.native_id, t.ts, t.role, t.user_kind, t.is_subagent,
                    _scrub(t.text), _scrub(t.reasoning), t.tokens_in, t.tokens_out,
                    t.tokens_cache, t.model, _scrub(t.raw_json),
                ]
                for t in result.turns
            ],
        )
    calls = []
    used_ids: set[str] = set()
    for call in result.tool_calls:
        cid = call.call_id or f"missing-{call.seq}"
        if cid in used_ids:
            cid = f"{cid}~{call.seq}"
        used_ids.add(cid)
        calls.append([
            sid, cid, call.turn_seq, call.seq, call.tool_name, call.tool_class,
            _scrub(call.key_arg), _scrub(call.input_json), _scrub(call.result_text),
            call.is_error, _scrub(call.error_text),
        ])
    if calls:
        con.executemany(
            """
            INSERT INTO tool_calls (
                sid, call_id, turn_seq, seq, tool_name, tool_class, key_arg, input_json,
                result_text, is_error, error_text
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            calls,
        )
    return len(result.turns), len(calls)

def _prune(con: duckdb.DuckDBPyConnection, live: set[str]) -> int:
    """Drop files (and their sessions) that are still on disk but no longer an entry, e.g. a transcript that
    turned out empty once its conversation db became the session. A file gone from disk keeps its sessions:
    the database is then the only copy left."""
    pruned = 0
    for (raw,) in con.execute("SELECT raw_path FROM files").fetchall():
        if raw in live or not Path(raw).is_file():
            continue
        con.execute("BEGIN TRANSACTION")
        try:
            _drop_raw(con, raw)
            con.execute("DELETE FROM files WHERE raw_path = ?", [raw])
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise
        pruned += 1
    return pruned

def _load_context(con: duckdb.DuckDBPyConnection, cfg: Config) -> tuple[int, list[tuple[str, str]]]:
    """Load every machine's context manifests into context_snapshots; returns (loaded, [(raw path, why)]).

    A separate path from the chat parsers: `_context` is not an agent, just a manifest per machine and week.
    A manifest already loaded with the same hash is skipped, so a rerun does nothing.
    """
    scon = duckdb.connect(str(state_db(cfg)), read_only=True)
    try:
        rows = scon.execute(
            "SELECT machine, rel_path, raw_path FROM collected WHERE agent = '_context' ORDER BY machine, rel_path"
        ).fetchall()
    finally:
        scon.close()
    loaded, errors = 0, []
    for machine, rel_path, raw_path in rows:
        path = Path(raw_path)
        if not path.is_file():
            continue  # gone from disk: the loaded row stays, it is the only copy
        try:
            digest = _sha256(path)
            data = json.loads(path.read_text())
            week = str(data.get("iso_week") or Path(rel_path).stem)
            stored = con.execute(
                "SELECT sha256 FROM context_snapshots WHERE machine = ? AND iso_week = ?", [machine, week]
            ).fetchone()
            if stored is not None and stored[0] == digest:
                continue
            files = data.get("files") or []
            osinfo = data.get("os") or {}
            # Work everything out before touching the stored row: a broken manifest must not cost the good one.
            values = [machine, week, data.get("collected_at"),
                      " ".join(str(osinfo.get(k, "")) for k in ("system", "release", "machine")).strip() or None,
                      len(data.get("repos") or []), len(files), sum(1 for f in files if f.get("present")),
                      json.dumps(data, sort_keys=True), digest, raw_path, datetime.now(timezone.utc)]
            con.execute("BEGIN TRANSACTION")
            con.execute("DELETE FROM context_snapshots WHERE machine = ? AND iso_week = ?", [machine, week])
            con.execute(
                """
                INSERT INTO context_snapshots
                    (machine, iso_week, collected_at, os, n_repos, n_files, n_present, manifest, sha256, raw_path, loaded_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                values,
            )
            con.execute("COMMIT")
            loaded += 1
        except (OSError, ValueError, AttributeError, TypeError, duckdb.Error) as exc:
            if isinstance(exc, duckdb.Error):
                try:
                    con.execute("ROLLBACK")
                except duckdb.Error:
                    pass  # nothing was open
            errors.append((raw_path, f"context manifest: {type(exc).__name__}: {exc}"))
    return loaded, errors

_SIDECARS = ("-wal", "-shm", "-journal", ".DS_Store")  # SQLite readers make these beside a raw database


def _place(cfg: Config, raw: str) -> str:
    """The path below raw/, so a moved data folder still counts as the same file."""
    parts = Path(raw).parts
    return "/".join(parts[parts.index("raw") + 1:]) if "raw" in parts else raw


def _incomplete(cfg: Config, con: duckdb.DuckDBPyConnection) -> tuple[int, dict[str, str]]:
    """(raw files the ledger should list and does not, sid -> place of loaded sessions that cannot be read again)."""
    scon = duckdb.connect(str(state_db(cfg)), read_only=True)
    try:
        listed = {os.path.normcase(row[0]) for row in scon.execute("SELECT raw_path FROM collected").fetchall()}
    finally:
        scon.close()
    missing = sum(1 for path in (cfg.data_dir / "raw").rglob("*")
                  if path.is_file() and not path.is_symlink() and not path.name.endswith(_SIDECARS)
                  and not is_temp(path.name) and os.path.normcase(str(path)) not in listed)
    owned = {sid: _place(cfg, raw) for sid, raw in con.execute("SELECT sid, raw_path FROM sessions").fetchall()
             if os.path.normcase(raw) not in listed or not Path(raw).is_file()}
    return missing, owned


_NAMED = 10  # failures named in one run's result; the count in `errors` is always complete


def _name_failure(cfg: Config, counts: dict, raw: str, why: str) -> None:
    named = counts.setdefault("failed_files", [])
    if len(named) < _NAMED:
        named.append(scrub_json(f"{_place(cfg, raw)}: {why}"[:300]))


def ingest(cfg: Config) -> dict:
    counts = {key: 0 for key in _KEYS}
    items, missing = _items(cfg)
    counts["errors"] += len(missing)
    for raw in missing:
        _name_failure(cfg, counts, raw, "missing from raw/")
    sig = _exclude_sig(cfg.exclude_cwds)
    con = connect(cfg)
    try:
        unlisted, owned = _incomplete(cfg, con)
        if unlisted:
            warnings.warn(f"the ledger in state/ is missing {unlisted} files: run `agent-lore restore`. "
                          "Nothing is pruned or replaced until then", stacklevel=2)
            counts["errors"] += 1
        for item in items:
            version = PARSER_VERSION[item.agent]
            raw = str(item.path)
            try:
                digest = _digest(item.agent, item.path)
                stored = con.execute(
                    """
                    SELECT f.sha256, f.parser_version, f.excluded,
                           coalesce(f.cwd, (SELECT any_value(s.cwd) FROM sessions s WHERE s.raw_path = f.raw_path)),
                           f.exclude_sig, f.scrub_version
                    FROM files f WHERE f.raw_path = ?
                    """,
                    [raw],
                ).fetchone()
                if stored is not None and stored[0] == digest and int(stored[1]) == version and stored[5] == SCRUB_VERSION:
                    if stored[4] is not None:  # many sessions: re-parse only when exclude_cwds changed
                        if stored[4] == sig:
                            counts["skipped"] += 1
                            continue
                    else:
                        now_excluded = excluded_cwd(stored[3], cfg.exclude_cwds)
                        if bool(stored[2]) == now_excluded:
                            counts["excluded" if now_excluded else "skipped"] += 1
                            continue
                        if now_excluded:  # newly excluded by config: no need to parse
                            _exclude(con, item, stored[3], digest, version)
                            counts["excluded"] += 1
                            continue
                        # excluded before, included now: parse and write it below
                parsed = PARSERS[item.agent](item.path)
                if isinstance(parsed, list):
                    kept = [r for r in parsed if not excluded_cwd(r.cwd, cfg.exclude_cwds)]
                    counts["excluded"] += len(parsed) - len(kept)
                    results = [(f"{item.agent}:{item.machine}:{r.session_id}", r) for r in kept]
                    file_cwd, file_sig = None, sig
                else:
                    if excluded_cwd(parsed.cwd, cfg.exclude_cwds):
                        _exclude(con, item, parsed.cwd, digest, version)
                        counts["excluded"] += 1
                        continue
                    results = [(item.sid, parsed)]
                    file_cwd, file_sig = parsed.cwd, None
            except Exception as exc:
                counts["errors"] += 1
                _name_failure(cfg, counts, raw, f"unreadable: {type(exc).__name__}: {exc}")
                continue
            here = _place(cfg, raw)  # never take over a session whose own file cannot be read again
            results = [(f"{sid}#{item.path.stem}" if owned.get(sid, here) != here else sid, r) for sid, r in results]
            counts["bad_lines"] += sum(r.bad_lines for _, r in results)
            try:
                keep = _cut_short(con, raw, results)
                if keep:
                    warnings.warn(f"{raw} now holds less than the database for {sorted(keep)}; the stored turns are kept", stacklevel=2)
                n_turns, n_calls = _write(con, cfg, item, results, digest, version, file_cwd, file_sig, keep)
            except Exception as exc:
                counts["errors"] += 1
                _name_failure(cfg, counts, raw, f"not stored: {type(exc).__name__}: {exc}")
                continue
            bad = sum(r.bad_lines for _, r in results)
            if bad and not n_turns:  # a few bad lines are normal (a file caught mid-write); nothing else is not
                counts["errors"] += 1
                _name_failure(cfg, counts, raw, f"unreadable: {bad} bad lines and no turns")
            counts["files"] += 1
            counts["sessions"] += len(results)
            counts["turns"] += n_turns
            counts["tool_calls"] += n_calls
        if not unlisted:  # a file may look superseded only because its replacement is not listed yet
            counts["pruned"] = _prune(con, {str(item.path) for item in items})
        _rescrub_stored(con)
        _rescrub_derived(con)
        counts["context_snapshots"], bad_context = _load_context(con, cfg)
        counts["errors"] += len(bad_context)
        for raw, why in bad_context:
            _name_failure(cfg, counts, raw, why)
        return counts
    finally:
        con.close()
