"""`agent-lore doctor`: is this machine set up and is the pipeline running? Read-only; never fixes anything.

Each check is ok, warn or fail. Only a fail makes the command exit non-zero.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from agent_lore import runlog
from agent_lore.config import Config
from agent_lore.db import db_path

MIN_FREE_GB = 20
CHECK_IN_DAYS = 8
WEEKLY_TASK = {"darwin": "com.agent-lore.weekly-backup", "win32": "agent-lore weekly backup"}


@dataclass
class Check:
    name: str
    status: str  # ok | warn | fail
    detail: str


def _run(cmd: list[str], timeout: int = 15) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None


def _data_dir(cfg: Config) -> list[Check]:
    if not cfg.data_dir.is_dir():
        return [Check("data_dir", "fail", f"{cfg.data_dir} does not exist")]
    checks = [Check("data_dir", "ok", str(cfg.data_dir))]
    free = shutil.disk_usage(cfg.data_dir).free / 1e9
    checks.append(Check("disk", "ok" if free >= MIN_FREE_GB else "warn", f"{free:,.0f} GB free"))
    raw = cfg.data_dir / "raw" / cfg.machine
    checks.append(Check("raw", "ok" if raw.is_dir() else "warn",
                        str(raw) if raw.is_dir() else f"{raw} missing: collect has not run here"))
    return checks


def _database(cfg: Config) -> Check:
    path = db_path(cfg)
    if not path.is_file():
        return Check("database", "warn", f"{path} missing: ingest has not run here")
    import duckdb
    try:
        con = duckdb.connect(str(path), read_only=True)
        try:
            n = con.execute("SELECT count(*) FROM sessions").fetchone()[0]
        finally:
            con.close()
    except duckdb.Error as exc:
        # A running ingest holds the write lock; that isn't a fault.
        return Check("database", "warn", f"can't open {path.name}: {str(exc).splitlines()[0][:120]}")
    return Check("database", "ok", f"{n:,} sessions")


def _schedule() -> Check:
    name = WEEKLY_TASK.get(sys.platform)
    if name is None:
        return Check("schedule", "warn", f"no scheduler check for {sys.platform}")
    if sys.platform == "darwin":
        done = _run(["launchctl", "list", name])
    else:
        done = _run(["schtasks", "/Query", "/TN", name])
    if done is None or done.returncode != 0:
        return Check("schedule", "warn", f"weekly task '{name}' is not installed")
    return Check("schedule", "ok", f"weekly task '{name}' installed")


def _archive_host(cfg: Config) -> Check:
    if not cfg.archive_host:
        return Check("archive_host", "ok", "this machine is the archive host (nothing to push)")
    if cfg.archive_host == "inbox":
        done = _run(["git", "ls-remote", "-q", cfg.inbox_repo], timeout=30) if cfg.inbox_repo else None
        if done is None or done.returncode != 0:
            return Check("archive_host", "fail", f"drop box {cfg.inbox_repo or '(inbox_repo not set)'} not reachable")
        return Check("archive_host", "ok", f"drop box {cfg.inbox_repo} reachable")
    done = _run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", cfg.archive_host, "echo ok"], timeout=20)
    if done is None or done.returncode != 0 or "ok" not in done.stdout:
        why = (done.stderr.strip().splitlines() or ["no answer"])[-1][:120] if done else "ssh did not finish"
        return Check("archive_host", "warn", f"{cfg.archive_host} not reachable: {why}")
    return Check("archive_host", "ok", f"{cfg.archive_host} reachable")


def _lmstudio(cfg: Config) -> Check:
    url = cfg.lmstudio_url.rstrip("/") + "/models"
    try:
        with urllib.request.urlopen(url, timeout=4) as resp:
            ok = resp.status == 200
    except (urllib.error.URLError, OSError, ValueError):
        ok = False
    # Only the judge needs it; it's a failure only where a judge model is configured.
    status = "ok" if ok else ("fail" if cfg.judge_kind == "local" and not cfg.judge_urls else "warn")
    return Check("lmstudio", status, f"{url} {'answers' if ok else 'not answering'}")


def _stages(cfg: Config, now: datetime) -> list[Check]:
    last = runlog.last_by_stage(cfg, now=now)
    expected = ["collect", "archive"] + (["push"] if cfg.archive_host else ["unpack", "ingest", "detect", "report"])
    if cfg.judge_name and not cfg.archive_host:
        expected[-1:-1] = ["judge", "patterns", "merge", "propose"]
    if cfg.diary_enabled and not cfg.archive_host:
        expected += ["index", "diary"]
    checks = []
    for stage in expected:
        row = last.get(stage)
        if row is None:
            checks.append(Check(f"last {stage}", "warn", "no run recorded yet"))
            continue
        age = now - datetime.fromisoformat(row["at"])
        status = "fail" if not row.get("ok") else ("ok" if age <= timedelta(days=CHECK_IN_DAYS) else "warn")
        checks.append(Check(f"last {stage}", status,
                            f"{row['at'][:16]} ({age.days} days ago){'' if row.get('ok') else ', failed'}"))
    return checks


def _unwritten(cfg: Config, now: datetime) -> list[Check]:
    """Days before yesterday that still have no current diary entry: the night run is skipping or failing."""
    if cfg.archive_host or not cfg.diary_enabled or not db_path(cfg).is_file():
        return []
    import duckdb

    from agent_lore.diary_select import gather
    today = now.astimezone().date()
    try:
        con = duckdb.connect(str(db_path(cfg)), read_only=True)
        try:
            found = gather(con, today - timedelta(days=14), today)
            saved = {}
            if con.execute("SELECT 1 FROM information_schema.tables WHERE table_name = 'diary'").fetchone():
                saved = {(sid, day): hashed
                         for sid, day, hashed in con.execute("SELECT sid, day, input_hash FROM diary").fetchall()}
        finally:
            con.close()
    except duckdb.Error:
        return []  # another run holds the database; the database check already says so
    yesterday = (today - timedelta(days=1)).isoformat()
    days = sorted({item.day for item in found
                   if item.day < yesterday and saved.get((item.sid, item.day)) != item.input_hash})
    if not days:
        return []
    return [Check("diary", "warn", f"{len(days)} day(s) still unwritten, oldest {days[0]}")]


def _check_ins(cfg: Config, now: datetime) -> list[Check]:
    """On the archive host: each producer's newest archive should be under a week old."""
    root = cfg.data_dir / "archive"
    if cfg.archive_host or not root.is_dir():
        return []
    checks = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        newest = max(folder.glob("*.tar.zst"), key=lambda p: p.stat().st_mtime, default=None)
        if newest is None:
            checks.append(Check(f"check-in {folder.name}", "warn", "no archives"))
            continue
        age = now - datetime.fromtimestamp(newest.stat().st_mtime, timezone.utc)
        checks.append(Check(f"check-in {folder.name}", "ok" if age <= timedelta(days=CHECK_IN_DAYS) else "fail",
                            f"{newest.name}, {age.days} days old"))
    return checks


def _mixed_judge(cfg: Config) -> list[Check]:
    """Mixed mode needs Jev's key in the environment and the Grok CLI on PATH (logged in)."""
    if cfg.judge_kind != "mixed":
        return []
    key = bool(os.environ.get("TYPESAFE_API_KEY"))
    grok = shutil.which("grok")
    return [Check("jev key", "ok" if key else "fail", "TYPESAFE_API_KEY " + ("set" if key else "is not set")),
            Check("grok cli", "ok" if grok else "fail", grok or "grok is not on PATH")]


def _opencode_candidates() -> list[Path]:
    """Where OpenCode's db may live. XDG_DATA_HOME wins; the Windows path is unconfirmed, so both are tried."""
    candidates = []
    xdg = os.environ.get("XDG_DATA_HOME")
    if xdg:
        candidates.append(Path(xdg) / "opencode" / "opencode.db")
    candidates.append(Path.home() / ".local" / "share" / "opencode" / "opencode.db")
    return candidates


def _claude_desktop_candidates() -> list[Path]:
    if sys.platform == "darwin":
        return [Path.home() / "Library" / "Application Support" / "Claude"]
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA")
        return [Path(appdata) / "Claude" if appdata else Path.home() / "AppData" / "Roaming" / "Claude"]
    return [Path.home() / ".config" / "Claude"]


def _presence(name: str, candidates: list[Path], note: str = "") -> Check:
    """Found or missing, by path only: these are never opened or read. A missing source is a warn, not a fail."""
    for path in candidates:
        if path.exists():
            return Check(name, "ok", f"found {path}{note}")
    return Check(name, "warn", "missing; checked " + ", ".join(str(p) for p in candidates) + note)


def _sources_present() -> list[Check]:
    return [
        _presence("source opencode", _opencode_candidates()),
        # Claude Desktop keeps no chats locally (they live on claude.ai); this only says whether the app is installed.
        _presence("source claude desktop", _claude_desktop_candidates(),
                  " (app data only: chats come from the claude.ai export)"),
    ]


def run(cfg: Config, now: datetime | None = None, network: bool = True) -> list[Check]:
    now = now or datetime.now(timezone.utc)
    checks = [Check("config", "ok", f"machine {cfg.machine}")]
    checks += _data_dir(cfg)
    checks.append(_database(cfg))
    checks.append(_schedule())
    checks += _sources_present()
    checks += _mixed_judge(cfg)
    if network:
        checks.append(_archive_host(cfg))
        checks.append(_lmstudio(cfg))
    checks += _stages(cfg, now)
    checks += _unwritten(cfg, now)
    checks += _check_ins(cfg, now)
    return checks


def failed(checks: list[Check]) -> bool:
    return any(c.status == "fail" for c in checks)


def as_rows(checks: list[Check]) -> list[dict]:
    return [{"check": c.name, "status": c.status, "detail": c.detail} for c in checks]

