"""Find past sessions from a sqlite index, so a search never opens the lore database.

The index is written to a temp file and swapped into place. A failed swap leaves the
previous index where it is: on Windows a reader can refuse the replace.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

from agent_lore.config import Config
from agent_lore.db import connect
from agent_lore.diary_render import diary_dir, reopen
from agent_lore.diary_select import local_day, parse_ts
from agent_lore.scrub import scrub

# Windows can refuse the replace while a search has the file open. Five tries, then keep the old index.
SWAP_RETRY_S = 2
_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
_SUMMARY_KEYS = ("title", "did", "decided", "left_open", "one_shot", "failed")


def index_path(cfg: Config) -> Path:
    return cfg.data_dir / "search.sqlite"


def _stamp(ts: str | None) -> tuple[datetime, str, str] | None:
    """UTC instant, sort key, and the local calendar day (the same day the diary files use)."""
    parsed = parse_ts(ts)
    if parsed is None:
        return None
    utc = parsed.astimezone(timezone.utc)
    return utc, utc.strftime("%Y-%m-%dT%H:%M:%SZ"), local_day(ts)


def _summary_text(raw: object) -> str:
    if not isinstance(raw, str):
        raw = "" if raw is None else str(raw)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    if not isinstance(data, dict):
        return raw
    parts = [data[key].strip() for key in _SUMMARY_KEYS if isinstance(data.get(key), str) and data[key].strip()]
    return "\n".join(parts)


def _collect(cfg: Config) -> tuple[list[tuple], list[tuple]]:
    con = connect(cfg)
    try:
        sessions = con.execute(
            "SELECT sid, coalesce(agent, ''), coalesce(machine, ''), coalesce(native_id, ''), "
            "coalesce(project, ''), cwd, started_at FROM sessions").fetchall()
        turns = con.execute(
            """SELECT sid, seq, ts, role, text FROM turns
               WHERE NOT coalesce(is_subagent, false)
                 AND length(trim(coalesce(text, ''))) > 0
                 AND (role = 'assistant' OR (role = 'user' AND user_kind = 'human'))
               ORDER BY sid, seq""").fetchall()
        diaries = con.execute("SELECT sid, day, summary, first_at, last_at FROM diary").fetchall()
    finally:
        con.close()

    known = {sid: (agent, machine, native_id, project, cwd, started_at)
             for sid, agent, machine, native_id, project, cwd, started_at in sessions}
    chunks: list[tuple] = []
    humans: dict[str, int] = {}
    latest: dict[str, tuple[datetime, str, str]] = {}

    def note(sid: str, ts: str | None) -> None:
        stamped = _stamp(ts)
        if stamped is None:
            return
        prev = latest.get(sid)
        if prev is None or stamped[0] > prev[0]:
            latest[sid] = stamped

    for sid, seq, ts, role, text in turns:
        if sid not in known:
            continue
        when = ts or known[sid][5]
        stamped = _stamp(when)
        chunks.append((sid, seq, when or "", stamped[1] if stamped else "", role, text, text.casefold()))
        if role == "user":
            humans[sid] = humans.get(sid, 0) + 1
        note(sid, when)

    diary_n: dict[str, int] = {}
    for sid, _day, summary, first_at, last_at in diaries:
        if sid not in known:
            continue
        text = _summary_text(summary)
        if not text.strip():
            continue
        when = last_at or first_at
        stamped = _stamp(when)
        n = diary_n.get(sid, 0)
        diary_n[sid] = n + 1
        chunks.append((sid, 1_000_000 + n, when or "", stamped[1] if stamped else "", "diary", text, text.casefold()))
        note(sid, when)

    indexed = []
    for sid in {row[0] for row in chunks}:
        agent, machine, native_id, project, cwd, _started = known[sid]
        info = latest.get(sid)
        indexed.append((sid, machine, agent, project, native_id, cwd,
                        info[2] if info else "", info[1] if info else "",
                        0 if humans.get(sid, 0) >= 2 else 1))
    return indexed, chunks


def _clear_tmp(tmp: Path) -> None:
    for extra in (tmp, Path(str(tmp) + "-wal"), Path(str(tmp) + "-shm")):
        if extra.is_file():
            extra.unlink()


def _write(tmp: Path, sessions: list[tuple], chunks: list[tuple]) -> None:
    con = sqlite3.connect(tmp)
    try:
        con.execute("""CREATE TABLE sessions (
            sid TEXT PRIMARY KEY, machine TEXT, agent TEXT, project TEXT, native_id TEXT, cwd TEXT,
            last_day TEXT, last_ts TEXT, one_shot INTEGER)""")
        con.execute("""CREATE TABLE chunks (
            sid TEXT, seq INTEGER, ts TEXT, ord TEXT, role TEXT, text TEXT, folded TEXT)""")
        con.execute("CREATE INDEX chunks_sid ON chunks(sid)")  # find() looks up one session at a time
        con.executemany("INSERT INTO sessions VALUES (?,?,?,?,?,?,?,?,?)", sessions)
        con.executemany("INSERT INTO chunks VALUES (?,?,?,?,?,?,?)", chunks)
        con.commit()
    finally:
        con.close()


def _swap(tmp: Path, path: Path) -> None:
    for attempt in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(SWAP_RETRY_S)


def build_index(cfg: Config) -> dict:
    path = index_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    _clear_tmp(tmp)
    sessions, chunks = _collect(cfg)
    _write(tmp, sessions, chunks)
    _swap(tmp, path)
    return {"sessions": len(sessions), "rows": len(chunks)}


def _open(cfg: Config) -> sqlite3.Connection:
    path = index_path(cfg)
    if not path.is_file():
        raise SystemExit("No search index yet. Run agent-lore index on the archive host.")
    # Read-only, so a search cannot create an empty index or write next to the swap.
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)


def _has(con: sqlite3.Connection, sid: str, term: str) -> bool:
    # instr, not LIKE: a search for 100% or save_all must not treat % and _ as wildcards.
    row = con.execute("SELECT 1 FROM chunks WHERE sid = ? AND instr(folded, ?) > 0 LIMIT 1", [sid, term]).fetchone()
    return row is not None


def _at(text: str, cf_pos: int) -> int:
    """Original index whose casefold reaches `cf_pos` (casefold can change a character's length)."""
    if cf_pos <= 0:
        return 0
    acc = 0
    for i, ch in enumerate(text):
        if acc >= cf_pos:
            return i
        acc += len(ch.casefold())
    return len(text)


def _snippet(text: str, term: str) -> str:
    pos = text.casefold().find(term)
    if pos < 0:
        chunk = text[:160]
    else:
        start = max(0, _at(text, pos) - 80)
        end = min(len(text), _at(text, pos + len(term)) + 80)
        chunk = text[start:end]
    flat = chunk.replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
    return scrub(flat).text


def _line(con: sqlite3.Connection, sid: str, term: str) -> str:
    row = con.execute(
        "SELECT text FROM chunks WHERE sid = ? AND instr(folded, ?) > 0 ORDER BY ord, seq LIMIT 1",
        [sid, term]).fetchone()
    return "" if row is None else _snippet(row[0], term)


def find(cfg: Config, words: str, since: str | None = None, project: str | None = None, limit: int = 10) -> list[dict]:
    terms = [word.casefold() for word in words.split()]
    con = _open(cfg)
    try:
        sql = ("SELECT sid, machine, agent, project, native_id, cwd, last_day "
               "FROM sessions WHERE 1 = 1")
        args: list[str] = []
        if since:
            sql += " AND last_day >= ?"
            args.append(since)
        if project:
            sql += " AND instr(lower(project), ?) > 0"
            args.append(project.lower())
        sql += " ORDER BY one_shot, last_ts DESC, sid"
        hits = []
        for sid, machine, agent, project_name, native_id, cwd, last_day in con.execute(sql, args):
            if len(hits) >= limit:
                break
            if terms and not all(_has(con, sid, term) for term in terms):
                continue
            hits.append({
                "last_day": last_day or "",
                "machine": machine or "",
                "agent": agent or "",
                "project": project_name or "",
                "native_id": native_id or "",
                "line": _line(con, sid, terms[0]) if terms else "",
                "reopen": reopen(agent or "", native_id or "", machine or "", cwd),
            })
        return hits
    finally:
        con.close()


def format_results(results: list[dict]) -> str:
    if not results:
        return "no match"
    blocks = []
    for hit in results:
        lines = [f"{hit['last_day']} {hit['machine']} {hit['agent']} {hit['project']} session {hit['native_id']}",
                 hit["line"]]
        if hit.get("reopen"):
            lines.append(hit["reopen"])
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def show(cfg: Config, native_id: str) -> str:
    con = _open(cfg)
    try:
        sids = [sid for (sid,) in con.execute("SELECT sid FROM sessions WHERE native_id = ?", [native_id])]
        if not sids:
            raise SystemExit(f"No session with id {native_id}.")
        marks = ",".join("?" * len(sids))
        rows = con.execute(
            f"""SELECT role, text FROM chunks
                WHERE sid IN ({marks}) AND role IN ('user', 'assistant')
                ORDER BY ord, seq, sid""", sids).fetchall()
        return "\n".join(f"{role}: {text}" for role, text in rows)
    finally:
        con.close()


def read_day(cfg: Config, day: str) -> str:
    # The day arrives over ssh. Refuse anything that is not a date before touching a path.
    if _DAY.fullmatch(day) is None:
        raise SystemExit(f"{day!r} is not a date. Use YYYY-MM-DD.")
    path = diary_dir(cfg) / f"{day}.md"
    if not path.is_file():
        raise SystemExit(f"No diary file for {day}.")
    return path.read_text(encoding="utf-8")
