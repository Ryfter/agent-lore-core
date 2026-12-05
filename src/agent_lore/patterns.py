"""Tier 3, grouping (docs/architecture.md, all code): confirmed incidents become patterns.

An incident joins a pattern by category + tool_class + error signature. The tool class and signature come from
the first failed tool call in the flag's turns (else its first tool call; a flag with no tool call, such as a
user correction, uses its rule as the signature). The signature is the error's first line with paths, quoted
text, numbers and ids replaced, so the same failure in two files or two projects lands in one pattern.

An incident is a moment, not a flag: flags from two rules that overlap in turns and land in one pattern count once.

The spec groups on project too; here project is an attribute instead (`projects`), because the costliest
patterns cross projects (an agent retrying `rm -rf` past a hook in nine repos is one pattern with a global fix,
not nine). The proposal step picks the target file from the projects a pattern touches.

`patterns` and `pattern_incidents` are rebuilt on every run from `incidents`; nothing in them is hand-edited.
A pattern's id is a hash of its key, so it stays the same from week to week while the pattern lasts.

Two tables survive the rebuild: `pattern_merges` (alias -> canonical: the merge step, merge.py, found that two
patterns are one problem, so the alias's incidents are counted under the canonical pattern) and
`pattern_summaries` (two sentences on what a pattern is).
"""
from __future__ import annotations

import hashlib
import re
from datetime import datetime, timedelta, timezone

from agent_lore.config import Config
from agent_lore.db import connect
from agent_lore.judge.pipeline import PROMPT_VERSION, ensure_schema

WEEKS = 4  # trend window

_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
# Lines that say a command failed but not why; the next line usually does.
_GENERIC = re.compile(r"^(exit code:? ?\d+|exit: ?\d+|script (completed|failed|error:)|wall time .*|output:|chunk id: .*|=+.*=+|"
                      r"process exited with code \d+|command failed.*|line \|.*|(created|completed) at: .*|\W*)$")
_PREFIX = re.compile(r"^(?:\S+ hook error:\s*|<tool_use_error>\s*|error:\s*|###\s*error\s*|"
                     r"encountered error in step execution:\s*)+")
_SUBS = [
    (re.compile(r"(?:[a-z]:)?[\\/][^\s'\"`:,;)]*[\\/][^\s'\"`:,;)]*"), "<path>"),  # /a/b, C:\a\b, ~/x/y
    (re.compile(r"`[^`]*`|\"[^\"]*\"|'[^']*'"), "<q>"),
    (re.compile(r"\b[0-9a-f]{8,}\b|\b[0-9a-f]{8}-[0-9a-f-]{27,}\b"), "<id>"),
    (re.compile(r"\d+"), "<n>"),
    (re.compile(r"\s+"), " "),
]

_SCHEMA = [
    """CREATE OR REPLACE TABLE patterns (
        pattern_id TEXT PRIMARY KEY, category TEXT, tool_class TEXT, signature TEXT,
        incidents INT, sessions INT, projects INT, project_list TEXT, agents TEXT, rules TEXT,
        total_cost INT, score DOUBLE, weekly TEXT, first_seen TIMESTAMPTZ, last_seen TIMESTAMPTZ,
        judge TEXT, built_at TIMESTAMPTZ, aliases TEXT)""",
    """CREATE OR REPLACE TABLE pattern_incidents (pattern_id TEXT, flag_id TEXT, sid TEXT, turn_from INT,
        turn_to INT, PRIMARY KEY (pattern_id, flag_id))""",
]


_PERSISTENT = [
    """CREATE TABLE IF NOT EXISTS pattern_merges (alias_id TEXT PRIMARY KEY, canonical_id TEXT, model TEXT,
        merged_at TIMESTAMPTZ)""",
    """CREATE TABLE IF NOT EXISTS pattern_summaries (pattern_id TEXT PRIMARY KEY, summary TEXT, model TEXT,
        summarized_at TIMESTAMPTZ)""",
]


def ensure_tables(con) -> None:
    for statement in _PERSISTENT:
        con.execute(statement)


def merges(con) -> dict[str, str]:
    """alias pattern id -> the pattern it was merged into."""
    ensure_tables(con)
    return dict(con.execute("SELECT alias_id, canonical_id FROM pattern_merges").fetchall())


def signature(error: str | None, rule: str) -> str:
    """A short, stable form of an error: 'blocked - recursive-force delete. the agent never runs <q>.'"""
    if not error or not error.strip():
        return f"({rule})"
    lines = [_PREFIX.sub("", ln.strip()) for ln in _ANSI.sub("", error).lower().splitlines()]
    line = next((ln for ln in lines if ln and not _GENERIC.match(ln)), "")
    # Codex: exec_command failed for `cmd`: CreateProcess { message: "Rejected(\"<reason>.\nReason: …"
    rejected = re.search(r'rejected\(\\*"([^\\".]+)', line)
    if rejected:
        line = "rejected: " + rejected.group(1)
    if line.startswith("traceback"):  # a Python traceback: the exception is its last line
        line = next((ln for ln in reversed(lines) if ln), line)
    # Keep what was refused, not the command it was in ("... requires approval: <the command>").
    line = re.split(r"(?<=requires approval)|(?<=require approval)|(?<=followed by)|</tool_use_error>", line)[0]
    for pattern, repl in _SUBS:
        line = pattern.sub(repl, line)
    return line.strip()[:90] or f"({rule})"


def _cost(value) -> int:
    try:
        return max(1, min(5, int(value)))
    except (TypeError, ValueError):
        return {"trivial": 1, "minor": 2, "moderate": 3, "major": 4, "severe": 5}.get(str(value).lower(), 1)


def build(cfg: Config, now: datetime | None = None) -> dict:
    if not cfg.judge_name:
        return {"skipped": "no judge in the config", "patterns": 0}
    now = now or datetime.now(timezone.utc)
    con = connect(cfg)
    try:
        ensure_schema(con)
        folded = merges(con)
        rows = con.execute(
            """SELECT f.flag_id, f.rule, f.sid, f.turn_from, f.turn_to, i.category, i.cost, s.project, s.agent,
                      epoch(TRY_CAST(coalesce(s.ended_at, s.started_at) AS TIMESTAMPTZ)),
                      (SELECT tool_class FROM tool_calls c WHERE c.sid = f.sid AND c.turn_seq BETWEEN f.turn_from
                         AND f.turn_to ORDER BY c.is_error DESC, c.turn_seq, c.seq LIMIT 1),
                      (SELECT error_text FROM tool_calls c WHERE c.sid = f.sid AND c.turn_seq BETWEEN f.turn_from
                         AND f.turn_to AND c.is_error ORDER BY c.turn_seq, c.seq LIMIT 1)
               FROM incidents i JOIN flags f USING (flag_id) JOIN sessions s ON s.sid = f.sid
               WHERE i.judge = ? AND i.prompt_version = ?
                 AND coalesce(i.confirmed, i.confirmed_p >= ?)
               ORDER BY f.sid, f.turn_from, f.flag_id""",
            [cfg.judge_name, PROMPT_VERSION, cfg.judge_confirm_at],
        ).fetchall()
        groups: dict[str, dict] = {}
        for flag_id, rule, sid, t_from, t_to, category, cost, project, agent, when, tool_class, error in rows:
            key = (category or "unknown", tool_class or "none", signature(error, rule))
            own = hashlib.sha256("|".join(key).encode()).hexdigest()[:12]
            pid = folded.get(own, own)
            g = groups.setdefault(pid, {"key": key, "members": [], "sessions": set(), "projects": {}, "agents": set(),
                                        "rules": set(), "cost": 0, "weekly": [0] * WEEKS, "seen": [], "aliases": set(),
                                        "spans": {}})
            # Two rules often flag one moment (a blocked command is both a tool_error and a permission_denied);
            # it is one incident, so a flag overlapping one already counted in this pattern is skipped.
            spans = g["spans"].setdefault(sid, [])
            if any(a <= t_to and b >= t_from for a, b in spans):
                continue
            spans.append((t_from, t_to))
            if own == pid:
                g["key"] = key  # the canonical pattern's own key names the group, not the first alias seen
            else:
                g["aliases"].add(key[2])
            g["members"].append((flag_id, sid, t_from, t_to))
            g["sessions"].add(sid)
            g["projects"][project or "(none)"] = g["projects"].get(project or "(none)", 0) + 1
            g["agents"].add(agent)
            g["rules"].add(rule)
            g["cost"] += _cost(cost)
            if when is not None:
                when = datetime.fromtimestamp(when, timezone.utc)
                g["seen"].append(when)
                age = (now - when).days // 7
                if 0 <= age < WEEKS:
                    g["weekly"][WEEKS - 1 - age] += 1  # oldest week first
        for statement in _SCHEMA:
            con.execute(statement)
        for pid, g in groups.items():
            category, tool_class, sig = g["key"]
            projects = sorted(g["projects"].items(), key=lambda kv: (-kv[1], kv[0]))
            con.execute(
                "INSERT INTO patterns VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [pid, category, tool_class, sig, len(g["members"]), len(g["sessions"]), len(projects),
                 ", ".join(f"{p} {n}" for p, n in projects), ", ".join(sorted(g["agents"])),
                 ", ".join(sorted(g["rules"])), g["cost"], g["cost"] / len(g["members"]) * len(g["sessions"]),
                 ",".join(map(str, g["weekly"])), min(g["seen"], default=None), max(g["seen"], default=None),
                 cfg.judge_name, now, " | ".join(sorted(g["aliases"]))[:600] or None])
            con.executemany("INSERT INTO pattern_incidents VALUES (?, ?, ?, ?, ?)",
                            [[pid, *m] for m in g["members"]])
        return {"incidents": sum(len(g["members"]) for g in groups.values()), "patterns": len(groups),
                "repeating": sum(len(g["sessions"]) > 1 for g in groups.values())}
    finally:
        con.close()


def top(con, n: int = 10, recent: bool = False) -> list[tuple]:
    """The costliest repeating patterns (score: mean cost × sessions, so one looping session can't top the list).

    recent: only patterns seen in the last WEEKS weeks; one that already stopped can't show a fix worked."""
    try:
        return con.execute(
            f"""SELECT pattern_id, category, tool_class, signature, incidents, sessions, project_list, agents, weekly
               FROM patterns WHERE sessions > 1 {"AND regexp_matches(weekly, '[1-9]')" if recent else ""}
               ORDER BY score DESC, pattern_id LIMIT ?""", [n]).fetchall()
    except Exception:  # no patterns table yet
        return []
