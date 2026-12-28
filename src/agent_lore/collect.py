from __future__ import annotations
import hashlib
import os
import re
import shutil
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import duckdb

from agent_lore.config import Config
from agent_lore.sources import SOURCES, SourceDef, discover

@dataclass
class CollectResult:
    copied: int = 0
    unchanged: int = 0
    errors: list[str] = field(default_factory=list)
    # The context manifest: "written", "unchanged", or None when not requested or it failed (see errors).
    context: str | None = None

_SCHEMA = """
CREATE TABLE IF NOT EXISTS collected (
    machine TEXT,
    agent TEXT,
    rel_path TEXT,
    size BIGINT,
    mtime_ns BIGINT,
    sha256 TEXT,
    raw_path TEXT,
    first_seen TIMESTAMPTZ,
    last_copied TIMESTAMPTZ,
    iso_week TEXT,
    PRIMARY KEY (machine, agent, rel_path)
)
"""

def _blank_sidecars(con, machine: str, agent: str, rel: str, dest: Path, when: datetime, week: str,
                    source: Path | None = None, travel: bool = False) -> None:
    """A database collected without a -wal gets an explicit empty one, so that an older -wal (left here, on the
    archive host, or in an old archive) is never replayed over it. `source` is given for a plain copy, whose own
    side files are collected as files of their own. `travel`: the database was just written, so the empty file
    goes into the same week's archive. Call only when `dest` is a good copy."""
    if not dest.is_file():
        return
    empty = hashlib.sha256(b"").hexdigest()
    for suffix in ("-wal", "-shm"):
        if source is not None and source.with_name(source.name + suffix).exists():
            continue
        side = dest.with_name(dest.name + suffix)
        present = side.is_symlink() or side.is_file()
        if not present and suffix == "-shm":
            continue  # SQLite rebuilds it; only the -wal holds data
        key = [machine, agent, rel + suffix]
        row = con.execute("SELECT sha256 FROM collected WHERE machine = ? AND agent = ? AND rel_path = ?", key).fetchone()
        blank = not side.is_symlink() and side.is_file() and not side.stat().st_size
        if blank and row is not None and row[0] == empty and not travel:
            continue
        if side.is_symlink():
            side.unlink()  # never truncate through a link
        if not blank:
            side.write_bytes(b"")
        if row is None:
            con.execute("INSERT INTO collected (machine, agent, rel_path, size, mtime_ns, sha256, raw_path, first_seen, "
                        "last_copied, iso_week) VALUES (?, ?, ?, 0, 0, ?, ?, ?, ?, ?)",
                        [*key, empty, str(side), when, when, week])
        else:
            con.execute("UPDATE collected SET size = 0, mtime_ns = 0, sha256 = ?, last_copied = ?, iso_week = ? "
                        "WHERE machine = ? AND agent = ? AND rel_path = ?", [empty, when, week, *key])


# One row per snapshot written with its tables dropped. A copy made before that (a plain file copy) has no row,
# so it is snapshotted again even though the source looks unchanged. Bump to force that again.
_SANITIZER = 1
DATABASES = (".db", ".vscdb", ".sqlite", ".sqlite3")
_SANITIZED = "CREATE TABLE IF NOT EXISTS sanitized (machine TEXT, agent TEXT, rel_path TEXT, version INT, PRIMARY KEY (machine, agent, rel_path))"


def _has_table(path: Path, table: str) -> bool:
    con = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        return con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", [table]).fetchone() is not None
    finally:
        con.close()


def state_db(cfg: Config) -> Path:
    path = cfg.data_dir / "state" / "collect.duckdb"
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    try:
        con.execute(_SCHEMA)
    finally:
        con.close()
    return path

def open_state(cfg: Config) -> duckdb.DuckDBPyConnection:
    path = state_db(cfg)
    con = duckdb.connect(str(path))
    con.execute(_SCHEMA)
    return con

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def is_temp(name: str) -> bool:
    """A half-written copy. A `.snapshot.tmp` can still hold the sign-in tables that collect drops."""
    return name.endswith((".copy-tmp", ".unpack-tmp")) or re.search(r"\.snapshot\.tmp(-journal|-wal|-shm)?$", name) is not None

def _wal(path: Path) -> Path:
    return path.with_name(path.name + "-wal")

def _signature(path: Path) -> tuple[int, int]:
    """Cheap change marker for a WAL-mode DB: new writes land in -wal while the .db mtime lags."""
    st = path.stat()
    size, mtime = st.st_size, st.st_mtime_ns
    try:
        wst = _wal(path).stat()
        size += wst.st_size
        mtime = max(mtime, wst.st_mtime_ns)
    except FileNotFoundError:
        pass
    return size, mtime

def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'

def _drop_tables(con: sqlite3.Connection, tables: tuple[str, ...]) -> None:
    for table in tables:
        con.execute(f"DROP TABLE IF EXISTS {_quote(table)}")
    con.commit()

def _drop_all_but(con: sqlite3.Connection, keep: tuple[str, ...]) -> None:
    """Drop every table, view and trigger except the `keep` tables. Search (virtual) tables go first: dropping
    one takes its own shadow tables with it."""
    for kind, name in con.execute("SELECT type, name FROM sqlite_master WHERE type IN ('view', 'trigger')").fetchall():
        con.execute(f"DROP {kind.upper()} IF EXISTS {_quote(name)}")
    virtual = [r[0] for r in con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND sql LIKE 'CREATE VIRTUAL%'").fetchall()]
    _drop_tables(con, tuple(t for t in virtual if t not in keep))
    rest = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
    _drop_tables(con, tuple(t for t in rest if t not in keep and not t.startswith("sqlite_")))


def _snapshot(path: Path, tmp: Path, drop: tuple[str, ...], keep: tuple[str, ...] = ()) -> None:
    """Read-only backup of a live SQLite DB into `tmp`, with `drop` tables removed and the space reclaimed."""
    src = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        dst = sqlite3.connect(tmp)
        try:
            dst.execute("PRAGMA journal_mode=DELETE")  # no -wal sidecar that could still hold dropped rows
            dst.execute("PRAGMA secure_delete=ON")
            src.backup(dst)
            _drop_tables(dst, drop)
            if keep:
                _drop_all_but(dst, keep)
            dst.execute("VACUUM")
            there = {r[0] for r in dst.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            left = there & set(drop) | ({t for t in there - set(keep) if not t.startswith("sqlite_")} if keep else set())
            if left:
                raise RuntimeError(f"tables survived the drop: {sorted(left)}")
        finally:
            dst.close()
    finally:
        src.close()

def _copy(path: Path, dest: Path) -> str:
    """Copy beside `dest`, then swap in: a full disk must not truncate the last good copy."""
    tmp = dest.with_name(dest.name + ".copy-tmp")
    tmp.unlink(missing_ok=True)  # a leftover would keep its mode, and a link would be written through
    try:
        shutil.copyfile(path, tmp)  # not copy2: it would restore the source's world-readable mode
        st = path.stat()
        os.utime(tmp, ns=(st.st_atime_ns, st.st_mtime_ns))
        digest = _sha256(tmp)
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
    return digest


def _collect_snapshot(path: Path, dest: Path, drop: tuple[str, ...], old_sha: str | None,
                      keep: tuple[str, ...] = ()) -> str | None:
    """Snapshot into dest and return its sha256, or None when the content equals old_sha (nothing moved)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".snapshot.tmp")
    try:
        tmp.unlink(missing_ok=True)
        _snapshot(path, tmp, drop, keep)
        digest = _sha256(tmp)
        if digest == old_sha and dest.exists():
            return None
        os.replace(tmp, dest)
        return digest
    finally:
        tmp.unlink(missing_ok=True)  # the temp holds secrets until dropped; never leave it behind
        for side in ("-journal", "-wal", "-shm"):
            tmp.with_name(tmp.name + side).unlink(missing_ok=True)

def _register(con: duckdb.DuckDBPyConnection, cfg: Config, agent: str, rel_s: str, path: Path, week: str) -> None:
    """Record one collected file (size, mtime, hash) so archive picks it up under `week`."""
    st = path.stat()
    now = datetime.now(timezone.utc)
    args = [st.st_size, st.st_mtime_ns, _sha256(path), str(path)]
    if con.execute("SELECT 1 FROM collected WHERE machine = ? AND agent = ? AND rel_path = ?",
                   [cfg.machine, agent, rel_s]).fetchone() is None:
        con.execute(
            """
            INSERT INTO collected (machine, agent, rel_path, size, mtime_ns, sha256, raw_path, first_seen, last_copied, iso_week)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [cfg.machine, agent, rel_s, *args, now, now, week],
        )
    else:
        con.execute(
            """
            UPDATE collected SET size = ?, mtime_ns = ?, sha256 = ?, raw_path = ?, last_copied = ?, iso_week = ?
            WHERE machine = ? AND agent = ? AND rel_path = ?
            """,
            [*args, now, week, cfg.machine, agent, rel_s],
        )

def _collect_context(con: duckdb.DuckDBPyConnection, cfg: Config, week: str, home: Path | None, result: CollectResult) -> None:
    """Write this week's context manifest and register it under the `_context` pseudo-agent."""
    from agent_lore import context
    try:
        path, wrote = context.write_manifest(cfg, week, home=home)
        rel_s = path.name
        registered = con.execute(
            "SELECT sha256 FROM collected WHERE machine = ? AND agent = ? AND rel_path = ?",
            [cfg.machine, context.AGENT, rel_s],
        ).fetchone()
        if wrote or registered is None:
            _register(con, cfg, context.AGENT, rel_s, path, week)
        result.context = "written" if wrote else "unchanged"
    except Exception as exc:  # the manifest is extra: it must never stop chats from being collected
        result.errors.append(f"context: {type(exc).__name__}: {exc}")

def collect(cfg: Config, sources: list[SourceDef] | None = None, home: Path | None = None,
            with_context: bool = False) -> CollectResult:
    from agent_lore.archive import current_week

    sources = SOURCES if sources is None else sources
    result = CollectResult()
    week = current_week()
    con = open_state(cfg)
    try:
        con.execute(_SANITIZED)
        for src in sources:
            try:
                found = discover(src, home=home)
            except OSError as exc:
                result.errors.append(f"{src.agent}: {exc}")
                continue
            for path, rel in found:
                rel_s = rel.as_posix()
                try:
                    if src.snapshot:
                        size, mtime_ns = _signature(path)
                    else:
                        st = path.stat()
                        size, mtime_ns = st.st_size, st.st_mtime_ns
                    row = con.execute(
                        "SELECT size, mtime_ns, sha256 FROM collected WHERE machine = ? AND agent = ? AND rel_path = ?",
                        [cfg.machine, src.agent, rel_s],
                    ).fetchone()
                    stale = bool(src.drop_tables or src.keep_tables) and con.execute(
                        "SELECT 1 FROM sanitized WHERE machine = ? AND agent = ? AND rel_path = ? AND version = ?",
                        [cfg.machine, src.agent, rel_s, _SANITIZER]).fetchone() is None
                    here = cfg.data_dir / "raw" / cfg.machine / src.agent / rel
                    database = path.name.endswith(DATABASES)
                    plain = None if src.snapshot else path
                    if row is not None and not stale and here.exists() and int(row[0]) == size and int(row[1]) == mtime_ns:
                        if database:
                            _blank_sidecars(con, cfg.machine, src.agent, rel_s, here, datetime.now(timezone.utc), week, plain)
                        result.unchanged += 1
                        continue
                    dest = cfg.data_dir / "raw" / cfg.machine / src.agent / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if src.require_table and not _has_table(path, src.require_table):
                        continue  # not a chat database this version understands; keep whatever was copied before
                    if src.snapshot:
                        digest = _collect_snapshot(path, dest, src.drop_tables, row[2] if row and not stale else None,
                                                   src.keep_tables)
                        _blank_sidecars(con, cfg.machine, src.agent, rel_s, dest, datetime.now(timezone.utc), week,
                                        travel=digest is not None)
                        if src.drop_tables or src.keep_tables:
                            con.execute("INSERT OR REPLACE INTO sanitized VALUES (?, ?, ?, ?)",  # only once both are done
                                        [cfg.machine, src.agent, rel_s, _SANITIZER])
                        if digest is None:  # same content: just refresh the signature so the cheap check skips next time
                            con.execute(
                                "UPDATE collected SET size = ?, mtime_ns = ? WHERE machine = ? AND agent = ? AND rel_path = ?",
                                [size, mtime_ns, cfg.machine, src.agent, rel_s],
                            )
                            result.unchanged += 1
                            continue
                    else:
                        digest = _copy(path, dest)
                    copied_at = datetime.now(timezone.utc)
                    if database and not src.snapshot:  # only now: a failed copy must leave the last good one whole
                        _blank_sidecars(con, cfg.machine, src.agent, rel_s, dest, copied_at, week, path, travel=True)
                    if row is None:
                        con.execute(
                            """
                            INSERT INTO collected
                                (machine, agent, rel_path, size, mtime_ns, sha256, raw_path, first_seen, last_copied, iso_week)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            [cfg.machine, src.agent, rel_s, size, mtime_ns, digest, str(dest), copied_at, copied_at, week],
                        )
                    else:
                        con.execute(
                            """
                            UPDATE collected
                            SET size = ?, mtime_ns = ?, sha256 = ?, raw_path = ?, last_copied = ?, iso_week = ?
                            WHERE machine = ? AND agent = ? AND rel_path = ?
                            """,
                            [size, mtime_ns, digest, str(dest), copied_at, week, cfg.machine, src.agent, rel_s],
                        )
                    result.copied += 1
                except (OSError, sqlite3.Error, RuntimeError) as exc:
                    result.errors.append(f"{path}: {exc}")
        if with_context:
            _collect_context(con, cfg, week, home, result)
        return result
    finally:
        con.close()
