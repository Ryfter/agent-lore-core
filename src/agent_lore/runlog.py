"""Stage run log: one JSON line per pipeline command, so the report and `doctor` can say what ran and what didn't."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from agent_lore.config import Config
from agent_lore.scrub import scrub_values

STAGES = ("collect", "archive", "push", "pull", "inbox", "unpack", "ingest", "index", "diary", "detect", "judge", "patterns", "merge", "propose", "report", "surface")


def runs_path(cfg: Config) -> Path:
    return cfg.data_dir / "state" / "runs.jsonl"


def record(cfg: Config, command: str, ok: bool, result: object, started: datetime) -> None:
    path = runs_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Error text can quote a command line or a config: clean it before it is kept. Through JSON first, so that
    # paths and dates become strings the scrubber sees.
    result = scrub_values(json.loads(json.dumps(result, default=str)))
    line = {
        "at": started.isoformat(timespec="seconds"),
        "seconds": round((datetime.now(timezone.utc) - started).total_seconds(), 1),
        "machine": cfg.machine,
        "command": command,
        "ok": ok,
        "result": result,
    }
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(line, default=str) + "\n")


def recent(cfg: Config, days: int = 7, now: datetime | None = None) -> list[dict]:
    """Runs from the last `days` days, oldest first. Unreadable lines are skipped."""
    path = runs_path(cfg)
    if not path.is_file():
        return []
    since = (now or datetime.now(timezone.utc)) - timedelta(days=days)
    out: list[dict] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
            at = datetime.fromisoformat(row["at"])
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            continue
        if at >= since:
            out.append(row)
    return out


def last_by_stage(cfg: Config, days: int = 3650, now: datetime | None = None) -> dict[str, dict]:
    last: dict[str, dict] = {}
    for row in recent(cfg, days, now):
        last[row.get("command", "?")] = row
    return last
