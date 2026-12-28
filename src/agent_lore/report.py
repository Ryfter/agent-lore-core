"""Weekly report (docs/architecture.md): pipeline health, this week's activity and rule statistics, as Markdown.

Written to `reports/YYYY-Www.md` in the data dir, never the repo. Error text is scrubbed before it is written.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from importlib.resources import files
from pathlib import Path

import duckdb

from agent_lore import outcomes, patterns, proposals, review, runlog
from agent_lore.collect import open_state
from agent_lore.config import Config
from agent_lore.db import connect
from agent_lore.judge.pipeline import MAX_TRIES, PROMPT_VERSION, ensure_schema, set_aside
from agent_lore.scrub import scrub, scrub_values

CHECK_IN_DAYS = 8  # a weekly producer whose newest archive is older than this missed a week
_NOISE = re.compile(r"[0-9a-f]{8,}|\d+|[A-Za-z]:\\[^\s'\"]+|/[^\s'\"]+")
# First lines that say only that something failed; the line after them says what.
_GENERIC = re.compile(r"(?i)^(exit(:| code)? *-?\d*|#+ *error:?|error:?|script (completed|failed)|wall time.*|output:?|script error:?|(created|completed) at:.*)$")


def _week(now: datetime) -> str:
    iso = now.isocalendar()
    return f"{iso.year}-W{iso.week:02d}"


def _rules() -> list[str]:
    return sorted(p.name.removesuffix(".sql") for p in files("agent_lore.rules").iterdir() if p.name.endswith(".sql"))


def _signature(text: str | None) -> str:
    """First telling line of an error with paths, hex and numbers blanked, so repeats group together."""
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    first = next((line for line in lines if not _GENERIC.match(line)), lines[0] if lines else "")
    return _NOISE.sub("…", first)[:120]


def _cell(text: object) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _table(head: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows]
    return out


def _machines(cfg: Config, con: duckdb.DuckDBPyConnection, now: datetime) -> list[list]:
    archive_root = cfg.data_dir / "archive"
    names = {cfg.machine}
    if archive_root.is_dir():
        names |= {p.name for p in archive_root.iterdir() if p.is_dir()}
    names |= {m for (m,) in con.execute("SELECT DISTINCT machine FROM sessions WHERE machine IS NOT NULL").fetchall()}
    unpacked: dict[str, str] = {}
    state = open_state(cfg)
    try:
        if state.execute("SELECT 1 FROM information_schema.tables WHERE table_name = 'unpacked'").fetchone():
            # Formatted in SQL: fetching a TIMESTAMPTZ into Python needs pytz, which isn't installed everywhere.
            for archive, stamp in state.execute(
                "SELECT archive, strftime(unpacked_at AT TIME ZONE 'UTC', '%Y-%m-%d') FROM unpacked"
            ).fetchall():
                machine = Path(archive).parent.name
                unpacked[machine] = max(unpacked.get(machine, ""), f"{Path(archive).name} ({stamp})")
    finally:
        state.close()
    rows = []
    for name in sorted(names):
        newest = None
        folder = archive_root / name
        if folder.is_dir():
            newest = max(folder.glob("*.tar.zst"), key=lambda p: p.name, default=None)
        if newest is None:
            status, archive = "**no archive**", "—"
        else:
            age = now - datetime.fromtimestamp(newest.stat().st_mtime, timezone.utc)
            status = "checked in" if age <= timedelta(days=CHECK_IN_DAYS) else f"**missed** ({age.days} days)"
            archive = newest.name.removesuffix(".tar.zst")
        sessions, last = con.execute(
            "SELECT count(*), max(coalesce(ended_at, started_at)) FROM sessions WHERE machine = ?", [name]
        ).fetchone()
        rows.append([name, status, archive, unpacked.get(name, "—" if name != cfg.machine else "(this host)"),
                     sessions, (last or "—")[:10]])
    return rows


def _patterns(con: duckdb.DuckDBPyConnection) -> list[str]:
    rows = patterns.top(con)
    if not rows:
        return ["Patterns: none yet (built from confirmed incidents by `agent-lore patterns`)."]
    total = con.execute("SELECT count(*), count(*) FILTER (WHERE sessions > 1) FROM patterns").fetchone()
    out = ["## Top patterns", "",
           f"{total[0]:,} patterns from confirmed incidents, {total[1]:,} seen in more than one session. "
           f"The costliest repeating ones (weekly: the last {patterns.WEEKS} weeks, oldest first):", ""]
    folded = dict(con.execute("SELECT pattern_id, aliases FROM patterns WHERE pattern_id IN (SELECT unnest(?))",
                              [[r[0] for r in rows]]).fetchall())
    out += _table(["id", "category", "tool", "error signature", "incidents", "sessions", "projects", "agents",
                   "weekly"],
                  [[*r[:3], r[3] + (f" (+{folded[r[0]].count(' | ') + 1} merged)" if folded.get(r[0]) else ""), *r[4:]]
                   for r in rows])
    notes = con.execute("SELECT pattern_id, summary FROM pattern_summaries WHERE pattern_id IN (SELECT unnest(?))",
                        [[r[0] for r in rows]]).fetchall()
    said = dict(notes)
    if said:
        out += ["", "What they are:", ""] + [f"- `{r[0]}`: {said[r[0]]}" for r in rows if r[0] in said]
    return out


def _coverage(cfg: Config, con: duckdb.DuckDBPyConnection, now: datetime) -> list[str]:
    """How much of each recent week's judgeable flags the judge has covered (the share that outcomes can trust)."""
    rows = con.execute(
        """SELECT strftime(wk, '%G-W%V'), count(*), count(*) FILTER (WHERE judged) FROM (
               SELECT date_trunc('week', TRY_CAST(coalesce(s.ended_at, s.started_at) AS TIMESTAMPTZ)) AS wk,
                      EXISTS (SELECT 1 FROM incidents i WHERE i.flag_id = f.flag_id AND i.judge = ?
                              AND i.prompt_version = ?) AS judged
               FROM flags f JOIN sessions s USING (sid) WHERE NOT list_contains(?, f.rule)) t
           WHERE wk >= ? GROUP BY wk ORDER BY wk DESC""",
        [cfg.judge_name, PROMPT_VERSION, list(cfg.judge_skip_rules), now - timedelta(weeks=patterns.WEEKS)]).fetchall()
    if not rows:
        return []
    aside = set_aside(con, cfg.judge_name)
    out = ["", "Judging coverage by the week the flagged session ran (flags the judge will look at):", ""]
    out += _table(["week", "flags", "judged", "share"],
                  [[w, f"{n:,}", f"{j:,}", f"{100 * j // n}%"] for w, n, j in rows])
    if aside:
        out += ["", f"{aside} flag{'s' if aside != 1 else ''} set aside after {MAX_TRIES} failed tries "
                "(the model errors on that window every time)."]
    return out


def _proposals(cfg: Config) -> list[str]:
    allp = proposals.load_all(cfg)
    pending = [p for p in allp if p["status"] == "pending"]
    decided = len(allp) - len(pending)
    if not allp:
        return ["Proposals: none yet (drafted weekly for the top patterns by `agent-lore propose`)."]
    out = ["## Proposals waiting for review", "",
           f"{len(pending)} pending, {decided} decided. Review with `agent-lore review list --fetch`, then "
           "`review show|accept|reject <id>`.", ""]
    if pending:
        out += _table(["id", "incidents", "sessions", "target", "title"],
                      [[p["id"], p["evidence"]["incidents"], p["evidence"]["sessions"],
                        review.label(p), p["title"]] for p in pending])
    return out


def _outcomes(cfg: Config, now: datetime) -> list[str]:
    accepted = [p for p in proposals.load_all(cfg) if p["status"] == "accepted"]
    if not accepted:
        return ["Outcomes: none yet (an accepted fix is measured once it is live on the target repo's main branch)."]
    results = {r["id"]: r for r in outcomes.evaluate_all(cfg, now)}
    waiting = [p for p in accepted if p["id"] not in results]
    out = ["## Outcomes of accepted fixes", "",
           "Confirmed incidents of the pattern per 100 sessions of the agents that load the fix, the 28 days before it "
           "went live against up to 28 days after. A verdict waits for 14 days, 40 sessions each side and the judge "
           "covering 80% of the flags.", ""]
    rows = []
    for p in accepted:
        r = results.get(p["id"])
        if r is None:
            continue
        b, a = r["before"], r["after"]
        rows.append([p["id"], p["title"], r["pattern_id"], r["live_at"][:10],
                     f"{b['rate']:.1f} ({b['incidents']}/{b['sessions']})" if b else "—",
                     f"{a['rate']:.1f} ({a['incidents']}/{a['sessions']})" if a else "—",
                     f"**{r['verdict']}**", r["note"]])
    if rows:
        out += _table(["id", "fix", "pattern", "live since", "before", "after", "verdict", "why"], rows)
    if waiting:
        out += ["", f"{len(waiting)} accepted, not live yet: " + ", ".join(f"{p['id']} ({p['title']})" for p in waiting)
                + ". `agent-lore review sync` on the machine that holds your repos marks them live once they are merged."]
    return out


def _uncollected(con) -> list[str]:
    """Chat-shaped files each machine's last weekly scan found that nothing collects; NEW if no earlier week had it."""
    weeks: dict[str, list[list[dict]]] = {}
    for machine, blob in con.execute("SELECT machine, manifest FROM context_snapshots ORDER BY machine, iso_week").fetchall():
        found = json.loads(blob).get("uncollected")
        if found is not None:
            weeks.setdefault(machine, []).append(found)
    rows = []
    for machine, history in weeks.items():
        before = {f["folder"] for week in history[:-1] for f in week}
        rows += [[machine, f["folder"] + ("" if f["folder"] in before or len(history) == 1 else " **NEW**"),
                  f["files"], f["example"]] for f in history[-1]]
    if not rows:
        return []
    return ["## Chat history not being collected", "",
            "These look like chats and no source covers them. Add one, or list them as ignored.", "",
            *_table(["machine", "folder", "files", "for example"], rows), ""]


def _stage_rows(cfg: Config, now: datetime) -> list[list]:
    week = runlog.recent(cfg, 7, now)
    ever = runlog.last_by_stage(cfg, now=now)
    rows = []
    for stage in runlog.STAGES:
        runs = [r for r in week if r.get("command") == stage]
        if runs:
            last = runs[-1]
            state = "ok" if last.get("ok") else "**failed**"
            result = json.dumps(scrub_values(last.get("result")), default=str)[:120]  # older lines were kept as is
            rows.append([stage, f"{state} ({len(runs)} run{'s' if len(runs) != 1 else ''})", last["at"][:16], result])
        elif stage in ever:
            rows.append([stage, "**not run this week**", ever[stage]["at"][:16], ""])
        else:
            rows.append([stage, "never run here", "—", ""])
    return rows


def build(cfg: Config, now: datetime | None = None) -> str:
    now = now or datetime.now(timezone.utc)
    since = now - timedelta(days=7)
    con = connect(cfg)
    try:
        lines = [f"# agent-lore weekly report — {_week(now)}", "",
                 f"Generated {now.strftime('%Y-%m-%d %H:%M UTC')} on **{cfg.machine}**. "
                 f"\"This week\" means sessions active since {since.strftime('%Y-%m-%d %H:%M UTC')}.", ""]

        lines += ["## Pipeline health", "", "### Stages on this host", ""]
        lines += _table(["stage", "this week", "last run (UTC)", "result"], _stage_rows(cfg, now))
        lines += ["", "### Machines", ""]
        lines += _table(["machine", "status", "newest archive", "last unpacked", "sessions", "last activity"],
                        _machines(cfg, con, now))
        totals = con.execute(
            "SELECT (SELECT count(*) FROM sessions), (SELECT count(*) FROM turns), (SELECT count(*) FROM tool_calls),"
            " (SELECT count(*) FROM flags)"
        ).fetchone()
        lines += ["", f"Database: {totals[0]:,} sessions, {totals[1]:,} turns, {totals[2]:,} tool calls, "
                  f"{totals[3]:,} flags.", ""]
        lines += _uncollected(con)
        ensure_schema(con)
        if cfg.judge_name:
            judged = con.execute("SELECT count(*) FROM incidents WHERE judge = ? AND prompt_version = ?",
                                 [cfg.judge_name, PROMPT_VERSION]).fetchone()[0]
            waiting = con.execute(
                """SELECT count(*) FROM flags f WHERE NOT list_contains(?, f.rule) AND NOT EXISTS (SELECT 1
                   FROM incidents i WHERE i.flag_id = f.flag_id AND i.judge = ? AND i.prompt_version = ?)""",
                [list(cfg.judge_skip_rules), cfg.judge_name, PROMPT_VERSION]).fetchone()[0]
            endpoints = ", ".join(e for (e,) in con.execute(
                "SELECT DISTINCT endpoint FROM incidents WHERE judge = ? AND prompt_version = ? "
                "AND judged_at >= ? AND endpoint <> 'cache'", [cfg.judge_name, PROMPT_VERSION, since]).fetchall())
            lines.append(f"Judge: `{cfg.judge_name}` (prompt {PROMPT_VERSION}) via {endpoints or 'no endpoint this week'}. "
                         f"{judged:,} flags judged, **{waiting:,} deferred** to later runs.")
        else:
            lines.append("Judge (tier 2): off — no `judge_model` yet; it is chosen on the gold set. "
                         "Every flag waits unjudged.")
        if cfg.judge_name:
            lines += _coverage(cfg, con, now)
        lines += [""] + _patterns(con) + [""] + _proposals(cfg) + [""] + _outcomes(cfg, now) + [""]

        con.execute("""CREATE OR REPLACE TEMP TABLE week_sessions AS
                       SELECT * FROM sessions
                       WHERE TRY_CAST(coalesce(ended_at, started_at) AS TIMESTAMPTZ) >= ?""", [since])
        lines += ["## This week", ""]
        active = con.execute("""
            SELECT s.machine, s.agent, count(DISTINCT s.sid),
                   count(t.seq) FILTER (WHERE t.role = 'user' AND t.user_kind = 'human'),
                   (SELECT count(*) FROM tool_calls c WHERE c.sid IN (SELECT sid FROM week_sessions w
                        WHERE w.machine = s.machine AND w.agent = s.agent))
            FROM week_sessions s LEFT JOIN turns t ON t.sid = s.sid
            GROUP BY 1, 2 ORDER BY 1, 3 DESC""").fetchall()
        if active:
            lines += _table(["machine", "agent", "sessions", "human prompts", "tool calls"], [list(r) for r in active])
        else:
            lines.append("No sessions were active this week.")
        lines.append("")

        lines += ["## Rule statistics", "",
                  "Flags on this week's sessions, and all flags. \"Confirmed\" is the share of judged flags (all time) "
                  "the judge called a real problem; a low share marks a noisy rule.", ""]
        rows = []
        for rule in _rules():
            week_n, week_s, all_n = con.execute(
                """SELECT count(*) FILTER (WHERE sid IN (SELECT sid FROM week_sessions)),
                          count(DISTINCT sid) FILTER (WHERE sid IN (SELECT sid FROM week_sessions)),
                          count(*)
                   FROM flags WHERE rule = ?""", [rule]).fetchone()
            agents = con.execute(
                """SELECT s.agent, count(*) FROM flags f JOIN week_sessions s USING (sid)
                   WHERE f.rule = ? GROUP BY 1 ORDER BY 2 DESC""", [rule]).fetchall()
            judged, real = con.execute(
                """SELECT count(*), count(*) FILTER (WHERE coalesce(i.confirmed, i.confirmed_p >= 0.5)) FROM incidents i
                   JOIN flags f USING (flag_id) WHERE f.rule = ? AND i.judge = ? AND i.prompt_version = ?""",
                [rule, cfg.judge_name, PROMPT_VERSION]).fetchone()
            confirmed = f"{real / judged:.0%} of {judged}" if judged else "—"
            if rule in cfg.judge_skip_rules:
                confirmed = "not judged"
            rows.append([rule, week_n, week_s, all_n, confirmed, ", ".join(f"{a} {n}" for a, n in agents) or "—"])
        lines += _table(["rule", "this week", "sessions", "all time", "confirmed", "this week by agent"], rows)
        lines.append("")

        lines += ["## Most repeated this week", ""]
        for rule in ("tool_error", "permission_denied", "retry_loop"):
            evidence = con.execute(
                """SELECT f.evidence FROM flags f JOIN week_sessions s USING (sid) WHERE f.rule = ?""", [rule]
            ).fetchall()
            groups: dict[tuple[str, str], int] = {}
            for (raw,) in evidence:
                try:
                    ev = json.loads(raw)
                except (TypeError, json.JSONDecodeError):
                    continue
                key = (str(ev.get("tool") or "?"), _signature(ev.get("error")))
                groups[key] = groups.get(key, 0) + 1
            top = sorted(groups.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
            lines += [f"**{rule}**", ""]
            if top:
                lines += _table(["count", "tool", "error (first line)"],
                                [[n, tool, scrub(sig).text or "(empty)"] for (tool, sig), n in top])
            else:
                lines.append("None this week.")
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"
    finally:
        con.close()


def write(cfg: Config, now: datetime | None = None) -> Path:
    now = now or datetime.now(timezone.utc)
    path = cfg.data_dir / "reports" / f"{_week(now)}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build(cfg, now), encoding="utf-8")
    return path
