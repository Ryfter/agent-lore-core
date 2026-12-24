"""Rewrite `<data dir>/diary/YYYY-MM-DD.md` from the diary table.

Rows whose session is gone stay in the table and drop out of the file. A day file the table has never
mentioned is left alone, so rebuilding an empty table does not wipe history. `emptied` is the exception:
those days were just cleared on purpose.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, tzinfo
from pathlib import Path

from agent_lore.config import Config
from agent_lore.diary_select import parse_ts
from agent_lore.scrub import scrub


_RESUMABLE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]*")


def diary_dir(cfg: Config) -> Path:
    return cfg.data_dir / "diary"


def reopen(agent: str, native_id: str, machine: str, cwd: str | None) -> str | None:
    if not _RESUMABLE.fullmatch(native_id):
        return None  # the id comes from a transcript and the reader pastes it into a shell
    if agent == "claude_code":
        cmd = f"claude --resume {native_id}"
    elif agent == "codex":
        cmd = f"codex resume {native_id}"
    else:
        return None
    where = f"on {machine}, in {_flat(cwd)}" if cwd else f"on {machine}"
    return f"Reopen ({where}): {cmd}"


@dataclass(frozen=True)
class _Row:
    sid: str
    day: str
    agent: str
    machine: str
    native_id: str
    model: str
    summary: dict
    first_at: str | None
    last_at: str | None
    project: str
    cwd: str | None


def _local(ts: str | None, tz: tzinfo | None) -> datetime | None:
    parsed = parse_ts(ts)
    return None if parsed is None else parsed.astimezone(tz)


def _clock(moment: datetime) -> tuple[str, str]:
    # Built by hand: %-I is not valid on Windows.
    suffix = "AM" if moment.hour < 12 else "PM"
    hour = moment.hour % 12 or 12
    return f"{hour}:{moment.minute:02d}", suffix


def _span(first: str | None, last: str | None, tz: tzinfo | None) -> str | None:
    start = _local(first, tz)
    end = _local(last, tz)
    if start is None and end is None:
        return None
    if start is None:
        start = end
    if end is None:
        end = start
    left, start_suffix = _clock(start)
    right, end_suffix = _clock(end)
    if start_suffix == end_suffix:
        if left == right:
            return f"{left} {start_suffix}"
        return f"{left}-{right} {start_suffix}"
    return f"{left} {start_suffix}-{right} {end_suffix}"


def _flat(value: object) -> str:
    return str(value or "").replace("\r\n", " ").replace("\n", " ").replace("\r", " ")


def _meta(row: _Row, tz: tzinfo | None) -> str:
    parts = []
    span = _span(row.first_at, row.last_at, tz)
    if span:
        parts.append(span)
    parts.extend([row.machine, row.agent.replace("_", "-"), f"session {row.native_id}"])
    return ", ".join(parts)


def _entry(row: _Row, tz: tzinfo | None) -> str:
    project = _flat(row.project)
    if "failed" in row.summary:
        lines = [f"## {project}: summary not written", _meta(row, tz)]
        reopen_line = reopen(row.agent, row.native_id, row.machine, row.cwd)
        if reopen_line:
            lines.append(reopen_line)
        failed = _flat(row.summary.get("failed"))
        if failed:
            lines.append(failed)
        return "\n".join(lines)
    lines = [f"## {project}: {_flat(row.summary.get('title'))}", _meta(row, tz)]
    reopen_line = reopen(row.agent, row.native_id, row.machine, row.cwd)
    if reopen_line:
        lines.append(reopen_line)
    for key, label in (("did", "Did"), ("decided", "Decided"), ("left_open", "Left open")):
        value = _flat(row.summary.get(key))
        if value.strip():
            lines.append(f"- {label}: {value}")
    return "\n".join(lines)


def _one_shots(project: str, rows: list[_Row]) -> str:
    lines = [f"## {_flat(project)}: one-line jobs"]
    for row in rows:
        lines.append(f"- {_flat(row.summary.get('one_shot'))} "
                     f"({row.machine}, {row.agent.replace('_', '-')}, session {row.native_id})")
    return "\n".join(lines)


def _front(day: str, rows: list[_Row]) -> str:
    lists = {
        "machines": sorted({row.machine for row in rows if row.machine}),
        "agents": sorted({row.agent for row in rows if row.agent}),
        "models": sorted({row.model for row in rows if row.model}),
        "projects": sorted({row.project for row in rows if row.project}),
    }
    lines = ["---", f"id: agent-lore:diary:{day}", "restricted: true", "data_class: personal"]
    lines.extend(f"{key}: {json.dumps(value, ensure_ascii=False)}" for key, value in lists.items())
    lines.append("---")
    return "\n".join(lines)


def _document(day: str, rows: list[_Row], tz: tzinfo | None) -> str:
    blocks = []
    projects = sorted({row.project for row in rows})
    for project in projects:
        entries = sorted((row for row in rows if row.project == project and "one_shot" not in row.summary),
                         key=lambda row: (row.first_at or "", row.sid))
        shots = sorted((row for row in rows if row.project == project and "one_shot" in row.summary),
                       key=lambda row: (row.first_at or "", row.sid))
        blocks.extend(_entry(row, tz) for row in entries)
        if shots:
            blocks.append(_one_shots(project, shots))
    body = "\n\n".join(blocks)
    return scrub(f"{_front(day, rows)}\n\n# {day}\n\n{body}\n").text


def _load(summary: object) -> dict:
    if isinstance(summary, dict):
        return summary
    return json.loads(summary or "{}")


def _visible(con) -> list[_Row]:
    rows = con.execute(
        """SELECT d.sid, d.day, d.agent, d.machine, d.native_id, d.model, d.summary,
                  d.first_at, d.last_at, s.project, s.cwd
           FROM diary d JOIN sessions s ON s.sid = d.sid""").fetchall()
    return [_Row(sid, day, agent or "", machine or "", native_id or "", model or "", _load(summary),
                 first_at, last_at, project or "", cwd)
            for sid, day, agent, machine, native_id, model, summary, first_at, last_at, project, cwd in rows]


def render(con, out_dir: Path, tz: tzinfo | None = None, emptied: set[str] = frozenset()) -> list[Path]:
    """Rewrite each day that still has a session. Remove a day file only when every row is hidden, or the day is in `emptied`."""
    visible = _visible(con)
    by_day: dict[str, list[_Row]] = {}
    for row in visible:
        by_day.setdefault(row.day, []).append(row)
    known = {day for (day,) in con.execute("SELECT DISTINCT day FROM diary").fetchall()}
    remove = (known - set(by_day)) | (set(emptied) - set(by_day))
    written = []
    stuck = []  # another program holding one file must not leave the other days stale
    if by_day:
        out_dir.mkdir(parents=True, exist_ok=True)
    for day in sorted(by_day):
        path = out_dir / f"{day}.md"
        text = _document(day, by_day[day], tz)
        try:
            path.write_text(text, encoding="utf-8")
        except OSError:
            stuck.append(path.name)
            continue
        written.append(path)
    for day in sorted(remove):
        path = out_dir / f"{day}.md"
        try:
            if path.is_file():
                path.unlink()
        except OSError:
            stuck.append(path.name)
    if stuck:
        raise OSError(f"could not write {', '.join(stuck)}; the next diary run rewrites it")
    return written
