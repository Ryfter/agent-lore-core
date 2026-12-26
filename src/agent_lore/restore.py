"""Rebuild `state/collect.duckdb`, the list of files `ingest` reads, after it is lost.

Registers every file under `raw/<machine>/<agent>/`, then brings back from `archive/` any file `raw/` no longer
has. Nothing already on disk or already registered is changed.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import tarfile
import zstandard

from agent_lore.collect import _sha256, is_temp, open_state
from agent_lore.config import Config
from agent_lore.unpack import UnpackResult, _unpack_one

def _week(mtime: float) -> str:
    year, week, _ = datetime.fromtimestamp(mtime).isocalendar()
    return f"{year}-W{week:02d}"


def _register_raw(con, cfg: Config) -> int:
    known = set(con.execute("SELECT machine, agent, rel_path FROM collected").fetchall())
    added = 0
    now = datetime.now(timezone.utc)
    con.execute("BEGIN TRANSACTION")
    for path in sorted((cfg.data_dir / "raw").glob("*/*/**/*")):
        if path.is_symlink() or not path.is_file() or is_temp(path.name):
            continue
        machine, agent, *rest = path.relative_to(cfg.data_dir / "raw").parts
        key = (machine, agent, "/".join(rest))
        if key in known:
            continue
        st = path.stat()
        con.execute("INSERT INTO collected (machine, agent, rel_path, size, mtime_ns, sha256, raw_path, first_seen, "
                    "last_copied, iso_week) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [*key, st.st_size, st.st_mtime_ns, _sha256(path), str(path), now, now, _week(st.st_mtime)])
        added += 1
    con.execute("COMMIT")
    return added


def restore(cfg: Config) -> dict:
    con = open_state(cfg)
    result = UnpackResult()
    unpacked = 0
    try:
        registered = _register_raw(con, cfg)
        root = cfg.data_dir / "archive"
        for machine_dir in sorted(p for p in root.glob("*") if p.is_dir()):
            # Newest first: the first copy written is kept, so the latest version wins.
            for archive in sorted(machine_dir.glob("*.tar.zst"), reverse=True):
                try:
                    files, _ = _unpack_one(con, cfg, machine_dir.name, archive, archive.name.removesuffix(".tar.zst"),
                                           result, missing_only=True)
                    unpacked += files
                except (OSError, tarfile.TarError, zstandard.ZstdError) as exc:
                    result.errors.append(f"{archive.name}: {exc}")
    finally:
        con.close()
    return {"registered": registered, "unpacked": unpacked, "errors": result.errors[:20]}
