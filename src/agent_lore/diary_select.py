"""What one diary day is made from: human prompts and the last reply before the next one.

A one-shot session (a single human turn) is one entry, on that prompt's day, even when the reply lands after midnight.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone, tzinfo

CAP = 40_000
HEAD = 15_000  # over CAP: first 15,000 + last 25,000 characters


@dataclass(frozen=True)
class DayInput:
    sid: str
    day: str  # "YYYY-MM-DD", local
    text: str  # "User: ...\n\nAgent: ..." in turn order, capped
    first_at: str | None
    last_at: str | None
    one_shot: str | None  # first 100 chars of the human turn, when the session has exactly one
    fallback: str  # first 200 chars of the session's first human turn
    input_hash: str  # sha256 of day + text + one_shot


@dataclass(frozen=True)
class _Turn:
    seq: int
    day: str
    kind: str
    text: str
    at: str


def parse_ts(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        parsed = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)  # naive timestamps are UTC
    return parsed


def local_day(ts: str | None, tz: tzinfo | None = None) -> str | None:
    parsed = parse_ts(ts)
    if parsed is None:
        return None
    return parsed.astimezone(tz).date().isoformat()  # None: host local, with that date's DST offset


def _input_hash(day: str, text: str, one_shot: str | None) -> str:
    payload = json.dumps([day, text, one_shot], ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def _cap(text: str) -> str:
    if len(text) <= CAP:
        return text
    return text[:HEAD] + text[-(CAP - HEAD):]


def _select(turns: list[_Turn]) -> list[_Turn]:
    """Last non-empty assistant before each human turn, and the last assistant of the day."""
    chosen: list[_Turn] = []
    pending: _Turn | None = None
    for turn in turns:
        if turn.kind == "human":
            if pending is not None:
                chosen.append(pending)
                pending = None
            chosen.append(turn)
        elif turn.text.strip():
            pending = turn
    if pending is not None:
        chosen.append(pending)
    return chosen


def _line(turn: _Turn) -> str:
    return ("User: " if turn.kind == "human" else "Agent: ") + turn.text


def gather(con, since: date, today: date, tz: tzinfo | None = None) -> list[DayInput]:
    """Newest day first, then sid. Only since <= day < today. A session with no human turn is left out."""
    rows = con.execute(
        """SELECT s.sid, s.started_at, t.seq, t.ts, t.role, t.user_kind, t.is_subagent, t.text
           FROM sessions s JOIN turns t ON t.sid = s.sid
           WHERE (t.role = 'assistant' OR (t.role = 'user' AND t.user_kind = 'human'))
             AND s.sid IN (SELECT a.sid FROM turns a JOIN sessions b ON a.sid = b.sid
                           WHERE coalesce(a.ts, b.started_at) >= ?)
           ORDER BY s.sid, t.seq""", [(since - timedelta(days=2)).isoformat()]).fetchall()
    by_sid: dict[str, list[tuple]] = {}
    for sid, started_at, seq, ts, role, user_kind, is_subagent, text in rows:
        by_sid.setdefault(sid, []).append((started_at, seq, ts, role, user_kind, is_subagent, text or ""))

    found: list[DayInput] = []
    for sid, raw in by_sid.items():
        placed: list[_Turn] = []
        for started_at, seq, ts, role, user_kind, is_subagent, text in raw:
            if is_subagent:
                continue
            at = ts or started_at
            day = local_day(at, tz)
            if day is None:
                continue
            if role == "user" and user_kind == "human":
                placed.append(_Turn(seq, day, "human", text, at))
            elif role == "assistant":
                placed.append(_Turn(seq, day, "assistant", text, at))
        humans = [turn for turn in placed if turn.kind == "human"]
        if not humans:
            continue
        one_shot = humans[0].text[:100] if len(humans) == 1 else None
        fallback = humans[0].text[:200]
        by_day: dict[str, list[_Turn]] = {}
        for turn in placed:
            if one_shot is not None and turn.day != humans[0].day:
                continue
            by_day.setdefault(turn.day, []).append(turn)
        for day, day_turns in by_day.items():
            got = date.fromisoformat(day)
            if not since <= got < today:
                continue
            chosen = _select(day_turns)
            if not chosen:
                continue
            text = _cap("\n\n".join(_line(turn) for turn in chosen))
            order = sorted(chosen, key=lambda turn: (parse_ts(turn.at), turn.seq))
            found.append(DayInput(sid, day, text, order[0].at, order[-1].at, one_shot, fallback,
                                  _input_hash(day, text, one_shot)))
    found.sort(key=lambda item: item.sid)
    found.sort(key=lambda item: item.day, reverse=True)
    return found
