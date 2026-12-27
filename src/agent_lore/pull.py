"""On the archive host: fetch a producer's weekly archives over ssh.

For a producer that should not hold a login to the archive host (a work computer): the host logs in to the
producer instead, and only reads. The producer runs `collect` and `archive`; it is a Windows machine with OpenSSH.
An archive lands as `<name>.part` and replaces the older copy only after the sha256 matches; whatever the
older copy alone holds is kept beside it. A producer that is switched off is reported, not failed.
"""
from __future__ import annotations
import base64
import os
import re
import subprocess
from dataclasses import dataclass, field
from typing import NamedTuple

from agent_lore.archive import _keep_superseded
from agent_lore.config import Config
from agent_lore.push import _sha256

# The folder goes into PowerShell single quotes, and the names into paths, so only allow plain ones.
_DIR = re.compile(r"^[A-Za-z0-9._:/\\ ~-]+$")
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\.tar\.zst$")
_MACHINE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=20"]
_UNREACHABLE = ("timed out", "could not resolve", "no route to host", "network is unreachable",
                "connection refused", "host is down", "connection reset")


class Source(NamedTuple):
    host: str
    dir: str
    machine: str


class SshRemote:
    def listing(self, source: Source) -> dict[str, str]:
        """Archive name -> sha256, as the producer computes it."""
        folder = f"{source.dir.rstrip('/')}/archive/{source.machine}"
        script = ("$ProgressPreference='SilentlyContinue'; $ErrorActionPreference='Stop'; "
                  f"if (Test-Path -LiteralPath '{folder}') {{ Get-ChildItem -LiteralPath '{folder}' -Filter *.tar.zst "
                  "| ForEach-Object { (Get-FileHash -Algorithm SHA256 -LiteralPath $_.FullName).Hash + ' ' + $_.Name } }")
        # Encoded, so it runs the same whether the producer's ssh shell is cmd or PowerShell.
        encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
        try:
            out = subprocess.run(["ssh", *_OPTS, source.host, "powershell", "-NoProfile", "-EncodedCommand", encoded],
                                 capture_output=True, text=True, check=True).stdout
        except subprocess.CalledProcessError as exc:
            if exc.returncode == 255 and any(s in (exc.stderr or "").lower() for s in _UNREACHABLE):
                raise ConnectionError((exc.stderr or "").strip()) from exc
            raise
        rows = (line.strip().split(" ", 1) for line in out.splitlines())
        return {row[1]: row[0].lower() for row in rows if len(row) == 2 and len(row[0]) == 64}

    def get(self, source: Source, name: str, dest) -> None:
        remote = f"{source.host}:{source.dir.rstrip('/')}/archive/{source.machine}/{name}"
        subprocess.run(["scp", "-q", *_OPTS, remote, str(dest)], check=True, capture_output=True, text=True)


@dataclass
class PullResult:
    received: list[str] = field(default_factory=list)
    unchanged: int = 0
    offline: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def _why(exc: Exception) -> str:
    return (getattr(exc, "stderr", "") or str(exc)).strip()[:200]


def _source(cfg: Config, raw: dict) -> Source:
    source = Source(str(raw.get("host", "")), str(raw.get("dir", "")), str(raw.get("machine", "")))
    if not source.host or source.host.startswith("-") or not _DIR.fullmatch(source.dir) \
            or not _MACHINE.fullmatch(source.machine) or source.machine.lower() == cfg.machine.lower():
        raise ValueError(f"pull_from needs a host, a plain dir and another machine's name: {raw}")
    return source


def pull(cfg: Config, remote=None) -> PullResult:
    result = PullResult()
    remote = remote or SshRemote()
    for raw in cfg.pull_from:
        try:
            source = _source(cfg, raw)
            names = remote.listing(source)
        except ConnectionError:
            result.offline.append(str(raw.get("machine", "")))
            continue
        except (OSError, subprocess.CalledProcessError, ValueError) as exc:
            result.errors.append(f"{raw.get('machine', '?')}: {_why(exc)}")
            continue
        for name, sha in sorted(names.items()):
            rel = f"archive/{source.machine}/{name}"
            if not _NAME.fullmatch(name):
                result.errors.append(f"{rel}: unsafe name")
                continue
            dest = cfg.data_dir / "archive" / source.machine / name
            part = dest.with_name(name + ".part")
            try:
                if dest.is_file() and _sha256(dest) == sha:
                    result.unchanged += 1
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                remote.get(source, name, part)
                if _sha256(part) != sha:
                    result.errors.append(f"{rel}: checksum mismatch")
                    continue
                if dest.is_file():
                    _keep_superseded(dest, part)
                os.replace(part, dest)
                result.received.append(rel)
            except (OSError, subprocess.CalledProcessError) as exc:
                result.errors.append(f"{rel}: {_why(exc)}")
            finally:
                part.unlink(missing_ok=True)
    return result
