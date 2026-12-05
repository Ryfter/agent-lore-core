"""Tier 3, outcomes (docs/architecture.md): did an accepted fix cut its pattern?

A fix is *live* once its text is in the target file on the repo's default branch (checked by content, so a merge,
a squash and a rebase all count; the date is the commit that brought it in). From then on the weekly job compares
the pattern's rate before and after: confirmed incidents per 100 sessions of the agents that load the target file
(and, for a project file, only that project), over the 28 days before and up to 28 days after.

The verdict waits ("insufficient data") until the after-period is at least 14 days long, both periods have 40
sessions, and the judge has covered 80% of the flags of the pattern's rules in both: an uncovered week would
read as a drop that never happened. Limits: it is a before/after comparison with no control group, and many
patterns fade on their own, so "worked" means the rate fell by the target, not proof of cause.
"""
from __future__ import annotations

import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

from agent_lore import patterns
from agent_lore.config import Config
from agent_lore.db import connect
from agent_lore.judge.pipeline import PROMPT_VERSION, ensure_schema
from agent_lore.proposals import find_repo, load_all, save

BEFORE_DAYS = 28
AFTER_DAYS = 28
MIN_DAYS = 14
MIN_SESSIONS = 40
MIN_COVERAGE = 0.8
DIDNT_WORK_AT = 0.8  # an after-rate this share of the before-rate or more is no improvement

_TS = "TRY_CAST(coalesce(s.ended_at, s.started_at) AS TIMESTAMPTZ)"


def needle(proposal: dict) -> str:
    """The line of the fix's text used to recognise it in the target file."""
    for line in (proposal.get("text") or "").splitlines():
        if len(line.strip()) >= 12:
            return line.strip()
    return ""


def _git(repo: Path, *args: str, run=subprocess.run) -> tuple[int, str]:
    out = run(["git", "-C", str(repo), *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    return out.returncode, out.stdout


def live_since(repo: Path, proposal: dict, ref: str, run=subprocess.run) -> datetime | None:
    """When the fix's text reached `ref` in the target file, or None if it is not there."""
    line, path = needle(proposal), proposal["target"]["path"]
    if not line or not path:
        return None
    code, content = _git(repo, "show", f"{ref}:{path}", run=run)
    if code != 0 or line not in content:
        return None
    _, log = _git(repo, "log", ref, "-m", "--first-parent", "-S", line, "--format=%cI", "--", path, run=run)
    dates = [d for d in log.splitlines() if d.strip()]
    return datetime.fromisoformat(dates[-1]).astimezone(timezone.utc) if dates else datetime.now(timezone.utc)


def default_ref(repo: Path, run=subprocess.run) -> str | None:
    for ref in ("origin/main", "origin/master", "main", "master"):
        if _git(repo, "rev-parse", "--verify", "-q", ref, run=run)[0] == 0:
            return ref
    return None


def sync(cfg: Config, run=subprocess.run) -> dict:
    """Mark accepted proposals live once their text is on the target repo's default branch."""
    from agent_lore.review import _send  # late: review imports this module's neighbours
    live, waiting, errors = [], 0, []
    for p in load_all(cfg):
        if p["status"] != "accepted" or p.get("live_at") or not p.get("branch"):
            continue
        repo = find_repo(cfg, p["target"]["repo"])
        if repo is None:
            errors.append(f"{p['id']}: repo {p['target']['repo']} is not under a dev root here")
            continue
        _git(repo, "fetch", "-q", "origin", run=run)  # a failed fetch just leaves the last known state
        ref = default_ref(repo, run=run)
        when = live_since(repo, p, ref, run=run) if ref else None
        if when is None:
            waiting += 1
            continue
        p["live_at"] = when.isoformat()
        save(cfg, p)
        try:
            _send(cfg, p)
        except (subprocess.CalledProcessError, OSError) as exc:
            errors.append(f"{p['id']}: not sent to the archive host: {exc}"[:200])
        live.append(p["id"])
    return {"live": live, "waiting": waiting, "errors": errors}


def mark_live(cfg: Config, proposal: dict, when: datetime) -> dict:
    from agent_lore.review import _send
    proposal["live_at"] = when.astimezone(timezone.utc).isoformat()
    save(cfg, proposal)
    _send(cfg, proposal)
    return proposal


def _where(agents: list[str], project: str | None, start: datetime, end: datetime) -> tuple[str, list]:
    sql = f"{_TS} >= ? AND {_TS} < ? AND list_contains(?, s.agent)"
    params: list = [start, end, agents]
    if project:
        sql += " AND lower(s.project) = lower(?)"
        params.append(project)
    return sql, params


def _period(con, cfg: Config, pattern_id: str, rules: list[str], agents: list[str], project: str | None,
            start: datetime, end: datetime) -> dict:
    where, params = _where(agents, project, start, end)
    sessions = con.execute(f"SELECT count(*) FROM sessions s WHERE {where}", params).fetchone()[0]
    incidents = con.execute(
        f"SELECT count(*) FROM pattern_incidents pi JOIN sessions s USING (sid) WHERE pi.pattern_id = ? AND {where}",
        [pattern_id, *params]).fetchone()[0]
    flags, judged = con.execute(
        f"""SELECT count(*), count(*) FILTER (WHERE EXISTS (SELECT 1 FROM incidents i WHERE i.flag_id = f.flag_id
                  AND i.judge = ? AND i.prompt_version = ?))
            FROM flags f JOIN sessions s USING (sid) WHERE list_contains(?, f.rule) AND {where}""",
        [cfg.judge_name, PROMPT_VERSION, rules, *params]).fetchone()
    return {"sessions": sessions, "incidents": incidents, "flags": flags,
            "coverage": (judged / flags) if flags else 1.0,
            "rate": (100 * incidents / sessions) if sessions else 0.0}


def evaluate(cfg: Config, con, proposal: dict, now: datetime | None = None) -> dict:
    """The verdict for one live proposal: worked / partly / didn't work / insufficient data, with the numbers."""
    now = now or datetime.now(timezone.utc)
    live = datetime.fromisoformat(proposal["live_at"])
    pattern_id = patterns.merges(con).get(proposal["pattern_id"], proposal["pattern_id"])  # it may have been merged
    out = {"id": proposal["id"], "pattern_id": pattern_id, "live_at": proposal["live_at"],
           "before": None, "after": None}
    row = con.execute("SELECT rules FROM patterns WHERE pattern_id = ?", [pattern_id]).fetchone()
    if row is None:
        return {**out, "verdict": "insufficient data", "note": "the pattern is no longer in the pattern table"}
    rules = [r.strip() for r in row[0].split(",") if r.strip()]
    agents = proposal["target"].get("agents") or []
    project = proposal["target"]["repo"] if proposal["target"].get("scope") == "project" else None
    days = (now - live).days
    after_end = min(now, live + timedelta(days=AFTER_DAYS))
    out["before"] = _period(con, cfg, pattern_id, rules, agents, project, live - timedelta(days=BEFORE_DAYS), live)
    out["after"] = _period(con, cfg, pattern_id, rules, agents, project, live, after_end)
    before, after = out["before"], out["after"]
    if days < MIN_DAYS:
        return {**out, "verdict": "insufficient data", "note": f"live {days} days; waits for {MIN_DAYS}"}
    if min(before["sessions"], after["sessions"]) < MIN_SESSIONS:
        return {**out, "verdict": "insufficient data",
                "note": f"{before['sessions']} sessions before, {after['sessions']} after; needs {MIN_SESSIONS} each"}
    if min(before["coverage"], after["coverage"]) < MIN_COVERAGE:
        return {**out, "verdict": "insufficient data",
                "note": f"the judge covered {before['coverage']:.0%} of flags before and {after['coverage']:.0%} "
                        f"after; needs {MIN_COVERAGE:.0%}"}
    if before["rate"] == 0:
        return {**out, "verdict": "insufficient data", "note": "the pattern was absent in the weeks before"}
    ratio = after["rate"] / before["rate"]
    target = int((proposal.get("success_check") or {}).get("target_reduction") or 50)
    if ratio <= 1 - target / 100:
        verdict = "worked"
    elif ratio >= DIDNT_WORK_AT:
        verdict = "didn't work"
    else:
        verdict = "partly"
    return {**out, "verdict": verdict, "ratio": round(ratio, 2),
            "note": f"{before['rate']:.1f} to {after['rate']:.1f} per 100 sessions (target: down {target}%)"}


def evaluate_all(cfg: Config, now: datetime | None = None) -> list[dict]:
    live = [p for p in load_all(cfg) if p["status"] == "accepted" and p.get("live_at")]
    if not live:
        return []
    con = connect(cfg)
    try:
        ensure_schema(con)
        if not con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = 'patterns'").fetchone()[0]:
            # Patterns are built on the archive host only; elsewhere there is nothing to compare against.
            return [{"id": p["id"], "pattern_id": p["pattern_id"], "live_at": p["live_at"], "before": None,
                     "after": None, "verdict": "insufficient data",
                     "note": "no pattern data on this machine; run this on the archive host"} for p in live]
        return [evaluate(cfg, con, p, now) for p in live]
    finally:
        con.close()
