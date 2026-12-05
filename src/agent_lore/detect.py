from __future__ import annotations
import hashlib
import re
from collections import defaultdict
from datetime import datetime, timezone
from importlib.resources import files

from agent_lore.config import Config
from agent_lore.db import connect
from agent_lore.scrub import scrub

_RULE = re.compile(r"^--\s*rule:\s*([^|]+?)\s*\|")

def _rule_name(sql: str, fallback: str) -> str:
    first = sql.splitlines()[0].strip() if sql.strip() else ""
    match = _RULE.match(first)
    return match.group(1).strip() if match else fallback

def run_rules(cfg: Config) -> dict[str, int]:
    con = connect(cfg)
    try:
        counts: dict[str, int] = {}
        now = datetime.now(timezone.utc)
        rules = sorted(
            (path for path in files("agent_lore.rules").iterdir() if path.name.endswith(".sql")),
            key=lambda path: path.name,
        )
        for path in rules:
            sql = path.read_text(encoding="utf-8")
            name = _rule_name(sql, path.name.removesuffix(".sql"))
            rows = con.execute(sql).fetchall()
            inserted = 0
            seen: set[str] = set()
            for sid, turn_from, turn_to, severity, evidence in rows:
                flag_id = hashlib.md5(f"{name}{sid}{int(turn_from)}".encode()).hexdigest()
                if flag_id in seen:
                    continue
                seen.add(flag_id)
                if con.execute("SELECT 1 FROM flags WHERE flag_id = ?", [flag_id]).fetchone():
                    continue
                con.execute(
                    """
                    INSERT INTO flags (flag_id, rule, sid, turn_from, turn_to, severity, evidence, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [flag_id, name, sid, int(turn_from), int(turn_to), int(severity), evidence, now],
                )
                inserted += 1
            counts[name] = inserted
        return counts
    finally:
        con.close()

def build_window(con, sid: str, turn_from: int, turn_to: int, pad: int = 3, max_chars: int = 12000) -> str:
    turn_from = int(turn_from)
    turn_to = int(turn_to)
    if turn_to < turn_from:
        turn_from, turn_to = turn_to, turn_from
    turns = con.execute(
        "SELECT seq, role, text FROM turns WHERE sid = ? ORDER BY seq",
        [sid],
    ).fetchall()
    calls = con.execute(
        """
        SELECT turn_seq, tool_name, key_arg, result_text, is_error, error_text
        FROM tool_calls WHERE sid = ? ORDER BY seq
        """,
        [sid],
    ).fetchall()
    by_turn: dict[int, list] = defaultdict(list)
    for row in calls:
        by_turn[int(row[0])].append(row)

    def render(lo: int, hi: int, trim: bool) -> str:
        lines: list[str] = []
        for seq, role, text in turns:
            seq = int(seq)
            if seq < lo or seq > hi:
                continue
            body = text or ""
            if trim and len(body) > 1500:
                body = body[:1500]
            prefix = ">>> " if turn_from <= seq <= turn_to else ""
            lines.append(f"{prefix}[{seq}] {(role or '').upper()}: {body}")
            for _turn_seq, name, key, result, is_error, error in by_turn.get(seq, []):
                snippet = ((error if is_error else result) or "")[:300]
                err = " [ERROR]" if is_error else ""
                extra = f" {snippet}" if snippet else ""
                lines.append(f"    → {name}({key or ''}){err}{extra}")
        return scrub("\n".join(lines)).text

    lo = turn_from - pad
    hi = turn_to + pad
    text = render(lo, hi, False)
    while len(text) > max_chars and (lo < turn_from or hi > turn_to):
        if lo < turn_from:
            lo += 1
        else:
            hi -= 1
        text = render(lo, hi, False)
    if len(text) > max_chars:
        text = render(lo, hi, True)
    if len(text) > max_chars:
        text = text[:max_chars]
    return text
