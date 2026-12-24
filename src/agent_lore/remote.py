"""Run find and day on the archive host.

The words travel as JSON on stdin (ASCII, with non-ASCII escaped). They are never
placed on the ssh command line, so quotes and $(...) cannot be read as shell.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys

from agent_lore.config import Config
from agent_lore.scrub import printable

# Same characters push allows in a remote path. Single quotes are excluded, so the path
# can sit inside a PowerShell single-quoted literal.
_HOST_REPO = re.compile(r"^[A-Za-z0-9._:/\\ ~-]+$")


def why_unavailable(cfg: Config) -> str | None:
    if cfg.archive_host == "inbox":
        return "Remote search is unavailable: this machine uses the drop box, not the archive host."
    if not cfg.host_repo:
        return "Remote search is unavailable: host_repo is not set."
    return None


def _script(host_repo: str) -> str:
    # PowerShell 5.1 is the host's ssh shell, so this is New-Object rather than ::new.
    # UTF-8 is set here because the words are not: a reply that contains accents has to survive the trip back.
    return (
        "$env:PYTHONUTF8='1'; "
        "[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding $false; "
        f"Set-Location -LiteralPath '{host_repo}' -ErrorAction Stop; "
        "$uv = (Get-Command uv -ErrorAction SilentlyContinue).Source; "
        "if (-not $uv) { $uv = Join-Path $env:APPDATA 'Python\\Python314\\Scripts\\uv.exe' }; "
        "if (-not (Test-Path $uv)) { $uv = Join-Path $env:USERPROFILE '.local\\bin\\uv.exe' }; "
        "if (-not (Get-Command $uv -ErrorAction SilentlyContinue)) "
        "{ [Console]::Error.WriteLine('uv was not found on the archive host'); exit 127 }; "
        "& $uv run --frozen --quiet agent-lore remote; "
        "exit $LASTEXITCODE"
    )


def _reply(data: bytes) -> str:
    return printable(data.decode("utf-8", errors="replace").replace("\r\n", "\n"))


def send(cfg: Config, command: str, args: list[str], run=subprocess.run) -> int:
    if cfg.archive_host.startswith("-"):
        raise ValueError("archive_host must not start with '-'")
    if not _HOST_REPO.fullmatch(cfg.host_repo or ""):
        raise ValueError("host_repo must be set, and may hold only letters, digits, spaces and . _ : / \\ ~ -")
    payload = json.dumps({"command": command, "args": args}).encode("ascii")
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", cfg.archive_host, _script(cfg.host_repo)]
    out = run(cmd, input=payload, capture_output=True)
    if out.returncode == 255:
        print("The archive host is off or unreachable.", file=sys.stderr)
    elif out.returncode and out.stderr:
        sys.stderr.write(_reply(out.stderr))  # why the host's command failed
    if out.stdout:
        sys.stdout.write(_reply(out.stdout))
    return out.returncode


def parse(payload: str) -> list[str]:
    try:
        data = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise ValueError("remote payload is not JSON") from exc
    if not isinstance(data, dict):
        raise ValueError("remote payload must be an object")
    command = data.get("command")
    args = data.get("args")
    if command not in ("find", "day") or not isinstance(args, list) or not all(isinstance(item, str) for item in args):
        raise ValueError("remote command must be find or day with a list of strings")
    return [command, *args]
