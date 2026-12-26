"""On the archive host: unpack other machines' archives into raw/<machine>/ and register them for ingest.

Each archive holds the files a machine copied in that ISO week, so unpacking the weeks in order rebuilds that
machine's latest raw tree. A file is only replaced by the same or a later week, so an old archive that arrives
late can't roll a newer copy back. Unpacked files go into the `collected` table under their own machine, which
is what `ingest` reads.
"""
from __future__ import annotations
import hashlib
import os
import tarfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import zstandard

from agent_lore.collect import is_temp, open_state
from agent_lore.config import Config

_SCHEMA = """
CREATE TABLE IF NOT EXISTS unpacked (
    archive TEXT PRIMARY KEY,
    sha256 TEXT,
    files INT,
    unpacked_at TIMESTAMPTZ
)
"""

@dataclass
class UnpackResult:
    archives: list[str] = field(default_factory=list)
    files: int = 0
    older: int = 0
    unchanged: int = 0
    errors: list[str] = field(default_factory=list)

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def _member_parts(name: str) -> tuple[str, ...] | None:
    """`agent/rel/path`, refusing anything that could land outside raw/<machine>/."""
    path = PurePosixPath(name)
    parts = path.parts
    if path.is_absolute() or len(parts) < 2 or any(p in ("", ".", "..") or ":" in p or "\\" in p for p in parts):
        return None
    return parts

def _starts_with(long: Path, short: Path) -> bool:
    with long.open("rb") as a, short.open("rb") as b:
        for chunk in iter(lambda: b.read(1024 * 1024), b""):
            if a.read(len(chunk)) != chunk:
                return False
    return True

def _older_copy(tmp: Path, dest: Path, mtime: float) -> bool:
    """Whatever the dates say, never cut a file short with its own beginning; and on a tie keep the longer one.
    A -wal/-shm is left to the dates: emptying one is how it is meant to change."""
    if dest.name.endswith(("-wal", "-shm")) or not dest.is_file() or tmp.stat().st_size >= dest.stat().st_size:
        return False
    if abs(dest.stat().st_mtime - mtime) <= 0.00001:
        return True
    return dest.suffix == ".jsonl" and _starts_with(dest, tmp)

def _write(fh, dest: Path, mtime: float) -> str | None:
    """Put a member at `dest` and return its sha256, or None when `dest` holds more and was left alone."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".unpack-tmp")
    digest = hashlib.sha256()
    try:
        with tmp.open("wb") as out:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(chunk)
                out.write(chunk)
        if _older_copy(tmp, dest, mtime):
            tmp.unlink()
            return None
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return digest.hexdigest()

def _unpack_one(con, cfg: Config, machine: str, archive: Path, week: str, result: UnpackResult,
                missing_only: bool = False) -> tuple[int, int]:
    files = errors = 0
    with archive.open("rb") as raw:
        reader = zstandard.ZstdDecompressor().stream_reader(raw)
        with tarfile.open(fileobj=reader, mode="r|") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                parts = _member_parts(member.name)
                if parts is None:
                    result.errors.append(f"{archive.name}: unsafe member {member.name!r}")
                    errors += 1
                    continue
                agent, rel = parts[0], "/".join(parts[1:])
                if is_temp(parts[-1]):
                    continue
                row = con.execute(
                    "SELECT iso_week FROM collected WHERE machine = ? AND agent = ? AND rel_path = ?",
                    [machine, agent, rel],
                ).fetchone()
                dest = cfg.data_dir / "raw" / machine / Path(*parts)
                if missing_only and dest.exists():
                    continue
                newer = dest.is_file() and dest.stat().st_mtime - member.mtime > 0.00001
                if newer or (row is not None and row[0] is not None and row[0] > week):
                    result.older += 1
                    continue
                try:
                    fh = tar.extractfile(member)
                    if fh is None:
                        continue
                    digest = _write(fh, dest, member.mtime)
                    if digest is None:
                        result.older += 1
                        continue
                    os.utime(dest, (member.mtime, member.mtime))
                except OSError as exc:
                    result.errors.append(f"{archive.name}: {member.name}: {exc}")
                    errors += 1
                    continue
                now = datetime.now(timezone.utc)
                values = [member.size, int(member.mtime * 1_000_000_000), digest, str(dest), now, week]
                if row is None:
                    con.execute(
                        """
                        INSERT INTO collected
                            (machine, agent, rel_path, size, mtime_ns, sha256, raw_path, first_seen, last_copied, iso_week)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        [machine, agent, rel, *values[:4], now, now, week],
                    )
                else:
                    con.execute(
                        """
                        UPDATE collected
                        SET size = ?, mtime_ns = ?, sha256 = ?, raw_path = ?, last_copied = ?, iso_week = ?
                        WHERE machine = ? AND agent = ? AND rel_path = ?
                        """,
                        [*values, machine, agent, rel],
                    )
                files += 1
    return files, errors

def unpack(cfg: Config) -> UnpackResult:
    result = UnpackResult()
    root = cfg.data_dir / "archive"
    if not root.is_dir():
        return result
    con = open_state(cfg)
    try:
        con.execute(_SCHEMA)
        for machine_dir in sorted(p for p in root.iterdir() if p.is_dir() and p.name != cfg.machine):
            machine = machine_dir.name
            for archive in sorted(machine_dir.glob("*.tar.zst")):  # YYYY-Www sorts by week
                rel = archive.relative_to(cfg.data_dir).as_posix()
                open_tx = False
                try:
                    sha = _sha256(archive)
                    done = con.execute("SELECT sha256 FROM unpacked WHERE archive = ?", [rel]).fetchone()
                    if done is not None and done[0] == sha:
                        result.unchanged += 1
                        continue
                    week = archive.name.removesuffix(".tar.zst")
                    # One transaction per archive: a commit per file is very slow on Windows.
                    con.execute("BEGIN TRANSACTION")
                    open_tx = True
                    files, errors = _unpack_one(con, cfg, machine, archive, week, result)
                    con.execute("COMMIT")
                    open_tx = False
                except (OSError, tarfile.TarError, zstandard.ZstdError) as exc:
                    if open_tx:
                        con.execute("ROLLBACK")
                    result.errors.append(f"{rel}: {exc}")
                    continue
                result.files += files
                if errors == 0:  # leave it unrecorded so the next run retries it
                    con.execute(
                        "INSERT OR REPLACE INTO unpacked VALUES (?, ?, ?, ?)",
                        [rel, sha, files, datetime.now(timezone.utc)],
                    )
                    result.archives.append(rel)
    finally:
        con.close()
    return result
