"""Send this machine's archives to the archive host, and record each one only after the host's checksum matches.

The copy lands as `<name>.part` and is renamed only after the host's sha256 matches the local one, so a
half-copied archive never looks complete. An archive that is rewritten later in the week (new sha) is sent again.
"""
from __future__ import annotations
import hashlib
import re
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Protocol

from agent_lore.collect import open_state
from agent_lore.config import Config

_SCHEMA = """
CREATE TABLE IF NOT EXISTS pushed (
    rel_path TEXT PRIMARY KEY,
    sha256 TEXT,
    size BIGINT,
    confirmed_at TIMESTAMPTZ
)
"""

# Remote paths go into PowerShell single quotes, so only allow plain names.
_SAFE = re.compile(r"^[A-Za-z0-9._/-]+$")

class Transport(Protocol):
    def put(self, local: Path, rel: str) -> str:
        """Copy `local` to `<rel>.part` on the host and return the host's sha256 of it (lowercase hex)."""
    def commit(self, rel: str) -> None:
        """Rename `<rel>.part` to `<rel>`, replacing an older copy."""
    def discard(self, rel: str) -> None:
        """Remove `<rel>.part`."""

class SshTransport:
    """A Windows archive host runs OpenSSH with Windows PowerShell as its shell, so remote commands are PowerShell."""

    def __init__(self, host: str, base: str):
        self.host = host
        self.base = base.rstrip("/\\")
        if not self.base or not re.match(r"^[A-Za-z0-9._:/\\ ~-]+$", self.base):
            raise ValueError("archive_host_dir must be set, and may hold only letters, digits, spaces and . _ : / \\ ~ -")
        if host.startswith("-"):
            raise ValueError("archive_host must not start with '-'")
        self.opts = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=20"]

    def _remote(self, rel: str) -> str:
        if not _SAFE.fullmatch(rel):
            raise ValueError(f"unsafe archive path: {rel}")
        return f"{self.base}/{rel}"

    def _ps(self, command: str) -> str:
        out = subprocess.run(["ssh", *self.opts, self.host, command], capture_output=True, text=True, check=True)
        return out.stdout.strip()

    def put(self, local: Path, rel: str) -> str:
        part = self._remote(rel) + ".part"
        parent = str(PurePosixPath(part).parent)
        self._ps(f"New-Item -ItemType Directory -Force -Path '{parent}' | Out-Null")
        subprocess.run(["scp", "-q", *self.opts, str(local), f"{self.host}:{part}"], check=True)
        return self._ps(f"(Get-FileHash -Algorithm SHA256 -LiteralPath '{part}').Hash").lower()

    def commit(self, rel: str) -> None:
        final = self._remote(rel)
        self._ps(f"Move-Item -Force -LiteralPath '{final}.part' -Destination '{final}'")

    def discard(self, rel: str) -> None:
        self._ps(f"Remove-Item -Force -ErrorAction SilentlyContinue -LiteralPath '{self._remote(rel)}.part'")

@dataclass
class PushResult:
    sent: list[str] = field(default_factory=list)
    unchanged: int = 0
    errors: list[str] = field(default_factory=list)

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def outgoing(cfg: Config) -> list[tuple[Path, str]]:
    """This machine's weekly archives, plus any one-off snapshots, with their path relative to the data dir."""
    files = sorted((cfg.data_dir / "archive" / cfg.machine).glob("*.tar.zst"))
    files += sorted((cfg.data_dir / "snapshots").glob("*.tar.zst"))
    return [(path, path.relative_to(cfg.data_dir).as_posix()) for path in files]

def push(cfg: Config, transport: Transport | None = None) -> PushResult:
    result = PushResult()
    if transport is None:
        if not cfg.archive_host:
            return result  # this machine is the archive host, or push isn't configured
        transport = SshTransport(cfg.archive_host, cfg.archive_host_dir)
    con = open_state(cfg)
    try:
        con.execute(_SCHEMA)
        for path, rel in outgoing(cfg):
            try:
                sha = _sha256(path)
                row = con.execute("SELECT sha256 FROM pushed WHERE rel_path = ?", [rel]).fetchone()
                if row is not None and row[0] == sha:
                    result.unchanged += 1
                    continue
                remote_sha = transport.put(path, rel)
                if remote_sha != sha:
                    transport.discard(rel)
                    result.errors.append(f"{rel}: checksum mismatch on the archive host")
                    continue
                transport.commit(rel)
                con.execute(
                    "INSERT OR REPLACE INTO pushed VALUES (?, ?, ?, ?)",
                    [rel, sha, path.stat().st_size, datetime.now(timezone.utc)],
                )
                result.sent.append(rel)
            except (OSError, subprocess.CalledProcessError, ValueError) as exc:
                result.errors.append(f"{rel}: {exc}")
    finally:
        con.close()
    return result
