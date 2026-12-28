from __future__ import annotations
import hashlib
import os
import shutil
import sqlite3
import tempfile
import tarfile
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import zstandard

from agent_lore.config import Config
from agent_lore.collect import DATABASES, is_temp, open_state

def current_week() -> str:
    iso = datetime.now(timezone.utc).isocalendar()
    return f"{iso.year}-W{iso.week:02d}"

def _ensure_ledger(con, cfg: Config) -> None:
    """`archived` says which content of each file is already in a week's archive. On first use, a row counts as
    archived only if its week's archive was written after the file was last copied; anything else is packed again."""
    if con.execute("SELECT 1 FROM information_schema.tables WHERE table_name = 'archived'").fetchone():
        return
    con.execute("CREATE TABLE archived (machine TEXT, agent TEXT, rel_path TEXT, sha256 TEXT, iso_week TEXT, "
                "PRIMARY KEY (machine, agent, rel_path))")
    folder = cfg.data_dir / "archive" / cfg.machine
    for path in folder.glob("*.tar.zst"):
        written = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
        con.execute("INSERT OR REPLACE INTO archived SELECT machine, agent, rel_path, sha256, iso_week FROM collected "
                    "WHERE machine = ? AND iso_week = ? AND last_copied <= ?",
                    [cfg.machine, path.name.removesuffix(".tar.zst"), written])


_DATABASES = DATABASES


def _read(path: Path):
    """(tar, member) for every file in a .tar.zst, streamed."""
    with path.open("rb") as raw, tarfile.open(
            fileobj=zstandard.ZstdDecompressor().stream_reader(raw), mode="r|") as tar:
        for member in tar:
            if member.isfile():
                yield tar, member


def _hashes(fh, sizes: tuple[int, ...]) -> dict[int, str]:
    """sha256 of the first n bytes of `fh`, for each n in `sizes`."""
    digest, done, out = hashlib.sha256(), 0, {}
    for size in sorted(set(sizes)):
        while done < size:
            chunk = fh.read(min(1024 * 1024, size - done))
            if not chunk:
                break
            digest.update(chunk)
            done += len(chunk)
        out[size] = digest.hexdigest()
    return out


def _family(name: str) -> str:
    """A database and its -wal are one thing."""
    base = name.removesuffix("-wal")
    return base if base.endswith(_DATABASES) else name


# Large chat databases that change every day and only gain rows. Keeping each older copy would fill the disk, so
# one is kept only when the newer copy has fewer rows in some table.
_GROWING = ("t3/", "cursor_sdk/")


def _row_counts(tar, member) -> dict[str, int] | None:
    """{table: rows} of a database member, or None when it cannot be read."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "member.db"
        with path.open("wb") as fh:
            shutil.copyfileobj(tar.extractfile(member), fh)
        try:
            with closing(sqlite3.connect(path)) as con:
                names = [r[0] for r in con.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND sql NOT LIKE 'CREATE VIRTUAL%'")]
                return {n: con.execute(f'SELECT count(*) FROM "{n.replace(chr(34), "")}"').fetchone()[0] for n in names}
        except sqlite3.Error:
            return None


def _grown(old: Path, new: Path, names: set[str]) -> set[str]:
    """Those of `names` whose copy in `new` has at least as many rows in every table as the copy in `old`."""
    before = {m.name: _row_counts(t, m) for t, m in _read(old) if m.name in names}
    held = set()
    for tar, m in _read(new):
        was = before.get(m.name)
        if was is None:
            continue
        now = _row_counts(tar, m)
        if now is not None and all(now.get(table, 0) >= rows for table, rows in was.items()):
            held.add(m.name)
    return held


def _superseded(old: Path, new: Path) -> set[str]:
    """Members of `old` whose content `new` does not hold. A transcript that only grew is held; a database or
    any other file that changed is not. Raises when `old` cannot be read."""
    was = {m.name: (m.size, _hashes(t.extractfile(m), (m.size,))[m.size]) for t, m in _read(old)
           if not (is_temp(m.name.rsplit("/", 1)[-1]) or m.name.startswith("_context/") or m.name.endswith("-shm"))}
    held = set()
    for tar, m in _read(new):
        if m.name not in was:
            continue
        size, sha = was[m.name]
        appended = m.name.endswith(".jsonl") and m.size > size
        if (m.size == size or appended) and _hashes(tar.extractfile(m), (size,))[size] == sha:
            held.add(m.name)
    growing = {name for name in was if name not in held and name.startswith(_GROWING) and name.endswith(DATABASES)}
    if growing:
        held |= _grown(old, new, growing)
        held |= {name + "-wal" for name in held if name in growing}
    lost = {_family(name) for name, (size, _) in was.items() if name not in held and size}
    return {name for name in was if _family(name) in lost}


def _keep_superseded(old: Path, new: Path) -> None:
    """Before `new` replaces `old`, save what only `old` holds beside it, where nothing reads it by itself."""
    stamp = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S%f}"
    kept = old.with_name(f"{old.name}.kept-{stamp}")
    try:
        names = _superseded(old, new)
    except (OSError, tarfile.TarError, zstandard.ZstdError):
        shutil.copy2(old, kept)  # unreadable: keep all of it
        return
    if not names:
        return
    tmp = kept.with_name(kept.name + ".tmp")
    try:
        with tmp.open("wb") as fh:
            with zstandard.ZstdCompressor(level=10, threads=-1).stream_writer(fh, closefd=False) as zw:
                with tarfile.open(fileobj=zw, mode="w|") as out:
                    for tar, member in _read(old):
                        if member.name in names:
                            out.addfile(member, tar.extractfile(member))
        os.replace(tmp, kept)
    finally:
        tmp.unlink(missing_ok=True)


def archive_week(cfg: Config, iso_week: str | None = None) -> Path | None:
    week = iso_week or current_week()
    con = open_state(cfg)
    try:
        _ensure_ledger(con, cfg)
        # This week's files, plus (for the current week only) anything no archive holds yet.
        rows = con.execute(
            """
            SELECT c.agent, c.rel_path, c.raw_path, c.sha256
            FROM collected c LEFT JOIN archived a USING (machine, agent, rel_path)
            WHERE c.machine = ? AND (c.iso_week = ? OR a.iso_week = ?
                                     OR (? AND (a.sha256 IS NULL OR a.sha256 <> c.sha256)))
            ORDER BY c.agent, c.rel_path
            """,
            [cfg.machine, week, week, week == current_week()],
        ).fetchall()
    finally:
        con.close()
    rows = [row for row in rows if not is_temp(row[1])]
    if not rows:
        return None
    out = cfg.data_dir / "archive" / cfg.machine / f"{week}.tar.zst"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    compressor = zstandard.ZstdCompressor(level=19, threads=-1)
    try:
        with tmp.open("wb") as fh:
            with compressor.stream_writer(fh, closefd=False) as zw:
                with tarfile.open(fileobj=zw, mode="w|") as tar:
                    for agent, rel_path, raw_path, _ in rows:
                        here = cfg.data_dir / "raw" / cfg.machine / agent / rel_path  # survives a moved data folder
                        tar.add(here if here.is_file() else raw_path, arcname=f"{agent}/{rel_path}")
        if out.is_file():
            _keep_superseded(out, tmp)  # it may be the only copy
        os.replace(tmp, out)
        con = open_state(cfg)
        try:
            con.executemany("INSERT OR REPLACE INTO archived VALUES (?, ?, ?, ?, ?)",
                            [[cfg.machine, agent, rel_path, sha, week] for agent, rel_path, _, sha in rows])
        finally:
            con.close()
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return out
