import dataclasses
import os
import subprocess
from datetime import datetime, timedelta, timezone

import pytest

from agent_lore import outcomes, patterns, proposals, review
from agent_lore.config import Config
from agent_lore.db import connect
from agent_lore.judge.pipeline import PROMPT_VERSION, ensure_schema

NOW = datetime(2026, 11, 10, 12, tzinfo=timezone.utc)
LIVE = NOW - timedelta(days=30)


def _cfg(tmp_path):
    return Config(machine="m", data_dir=tmp_path / "data", dev_roots=[str(tmp_path / "dev")], judge_model="judge")


def _proposal(**kw):
    p = {"id": "p1", "pattern_id": "pat1", "created_at": LIVE.isoformat(), "status": "accepted", "reason": "",
         "target": {"repo": "dots", "path": "rules/x.md", "scope": "global", "agents": ["claude_code"]},
         "title": "Read before Edit", "text": "Call Read on the file before any Edit of it.", "rationale": "",
         "evidence": {}, "success_check": {"pattern_id": "pat1", "rules": "tool_error", "weekly_before": "",
                                           "target_reduction": 80},
         "branch": "agent-lore/p1", "live_at": LIVE.isoformat()}
    return {**p, **kw}


def _seed(cfg, before=(20, 50), after=(2, 50), unjudged_after=0, project="app", agent="claude_code"):
    """Sessions around LIVE; (incidents, sessions) before and after. Every incident belongs to pattern pat1."""
    con = connect(cfg)
    ensure_schema(con)
    for statement in patterns._SCHEMA:
        con.execute(statement)
    con.execute("INSERT INTO patterns (pattern_id, rules) VALUES ('pat1', 'tool_error')")
    n = 0

    def add(when, incident, judged=True, rule="tool_error"):
        nonlocal n
        n += 1
        sid = f"s{n}"
        con.execute("INSERT INTO sessions (sid, agent, machine, project, ended_at) VALUES (?, ?, 'm', ?, ?)",
                    [sid, agent, project, when.isoformat()])
        if incident or not judged:
            con.execute("INSERT INTO flags VALUES (?, ?, ?, 1, 1, 2, '{}', ?)", [f"f{n}", rule, sid, when])
        if incident and judged:
            con.execute("INSERT INTO incidents (flag_id, judge, prompt_version, confirmed_p, category, cost, confirmed)"
                        " VALUES (?, 'judge', ?, 0.9, 'x', 2, true)", [f"f{n}", PROMPT_VERSION])
            con.execute("INSERT INTO pattern_incidents VALUES ('pat1', ?, ?, 1, 1)", [f"f{n}", sid])

    for i in range(before[1]):
        add(LIVE - timedelta(days=1 + i * 27 / before[1]), i < before[0])
    for i in range(after[1]):
        add(LIVE + timedelta(days=1 + i * 26 / after[1]), i < after[0])
    for i in range(unjudged_after):
        add(LIVE + timedelta(days=2 + i % 20), True, judged=False)
    con.close()


def _verdict(cfg, **kw):
    con = connect(cfg)
    try:
        return outcomes.evaluate(cfg, con, _proposal(**kw), NOW)
    finally:
        con.close()


def test_a_big_drop_is_worked(tmp_path):
    cfg = _cfg(tmp_path)
    _seed(cfg, before=(20, 50), after=(2, 50))
    r = _verdict(cfg)
    assert r["verdict"] == "worked" and r["ratio"] == 0.1
    assert "40.0 to 4.0 per 100 sessions" in r["note"]


def test_no_change_is_didnt_work_and_half_is_partly(tmp_path):
    cfg = _cfg(tmp_path)
    _seed(cfg, before=(20, 50), after=(19, 50))
    assert _verdict(cfg)["verdict"] == "didn't work"
    cfg2 = _cfg(tmp_path / "two")
    _seed(cfg2, before=(20, 50), after=(10, 50))
    assert _verdict(cfg2)["verdict"] == "partly"


def test_it_waits_for_days_sessions_coverage_and_a_baseline(tmp_path):
    cfg = _cfg(tmp_path)
    _seed(cfg)
    assert "waits for 14" in _verdict(cfg, live_at=(NOW - timedelta(days=5)).isoformat())["note"]
    small = _cfg(tmp_path / "small")
    _seed(small, before=(5, 10), after=(1, 10))
    assert "needs 40 each" in _verdict(small)["note"]
    gap = _cfg(tmp_path / "gap")
    _seed(gap, after=(2, 50), unjudged_after=30)  # 30 unjudged flags against 2 judged ones after
    assert "judge covered" in _verdict(gap)["note"]
    absent = _cfg(tmp_path / "absent")
    _seed(absent, before=(0, 50), after=(0, 50))
    assert _verdict(absent)["note"] == "the pattern was absent in the weeks before"
    assert _verdict(cfg, live_at=(NOW - timedelta(days=5)).isoformat())["verdict"] == "insufficient data"


def test_only_agents_that_load_the_fix_and_its_project_count(tmp_path):
    other = _cfg(tmp_path / "other")
    _seed(other, agent="codex")  # a fix for Claude Code can't change Codex sessions
    assert "needs 40 each" in _verdict(other)["note"]
    scoped = _cfg(tmp_path / "scoped")
    _seed(scoped, project="elsewhere")
    p = {"target": {"repo": "app", "path": "AGENTS.md", "scope": "project", "agents": ["claude_code"]}}
    assert "needs 40 each" in _verdict(scoped, **p)["note"]
    assert _verdict(scoped, target={**p["target"], "repo": "elsewhere"})["verdict"] == "worked"


def test_a_missing_pattern_is_insufficient_data(tmp_path):
    cfg = _cfg(tmp_path)
    _seed(cfg)
    assert _verdict(cfg, pattern_id="gone")["note"] == "the pattern is no longer in the pattern table"


# --- going live -------------------------------------------------------------------------------------------------

def _git(repo, *args, **env):
    full = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@t", **env}
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True, env=full).stdout


def _repo(tmp_path):
    repo = tmp_path / "dots"
    (repo / "rules").mkdir(parents=True)
    (repo / "rules" / "other.md").write_text("# other\n")
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "init", GIT_COMMITTER_DATE="2026-10-01T10:00:00+00:00")
    _git(repo, "switch", "-q", "-c", "agent-lore/p1")
    (repo / "rules" / "x.md").write_text("# Read before Edit\n\nCall Read on the file before any Edit of it.\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "fix", GIT_COMMITTER_DATE="2026-10-05T10:00:00+00:00")
    _git(repo, "switch", "-q", "main")
    return repo


@pytest.mark.parametrize("how", ["no-ff", "ff", "squash"])
def test_live_since_sees_every_merge_style_and_dates_it_on_main(tmp_path, how):
    repo = _repo(tmp_path)
    p = _proposal()
    assert outcomes.live_since(repo, p, "main") is None  # not merged yet
    merge_day = "2026-10-20T09:00:00+00:00"
    if how == "no-ff":
        _git(repo, "merge", "-q", "--no-ff", "-m", "merge", "agent-lore/p1", GIT_COMMITTER_DATE=merge_day)
    elif how == "ff":
        _git(repo, "merge", "-q", "--ff-only", "agent-lore/p1")
    else:
        _git(repo, "merge", "-q", "--squash", "agent-lore/p1")
        _git(repo, "commit", "-q", "-m", "squashed", GIT_COMMITTER_DATE=merge_day)
    when = outcomes.live_since(repo, p, "main")
    assert when is not None
    expect = datetime(2026, 10, 5, 10, tzinfo=timezone.utc) if how == "ff" else datetime(2026, 10, 20, 9, tzinfo=timezone.utc)
    assert when == expect


def test_sync_marks_a_merged_fix_live_and_leaves_an_unmerged_one(tmp_path):
    cfg = _cfg(tmp_path)
    repo = _repo(tmp_path / "dev")
    proposals.save(cfg, _proposal(live_at=None))
    proposals.save(cfg, _proposal(id="p2", text="Never do the other thing at all.", live_at=None))
    _git(repo, "merge", "-q", "--no-ff", "-m", "merge", "agent-lore/p1", GIT_COMMITTER_DATE="2026-10-20T09:00:00+00:00")
    result = outcomes.sync(cfg)
    assert result["live"] == ["p1"] and result["waiting"] == 1
    assert proposals.load_all(cfg)[0]["live_at"].startswith("2026-10-20T09:00")
    assert outcomes.sync(cfg) == {"live": [], "waiting": 1, "errors": []}  # nothing twice


def test_record_makes_a_live_proposal_for_a_fix_made_by_hand(tmp_path):
    cfg = _cfg(tmp_path)
    p = review.record(cfg, "pat1", "soft-rm", datetime(2026, 10, 15, tzinfo=timezone.utc), ["claude_code"],
                      reduction=80, note="deletes go to a trash", now=NOW)
    assert p["status"] == "accepted" and p["live_at"].startswith("2026-10-15") and p["kind"] == "manual"
    assert "recorded by hand" in review.show(cfg, p["id"])
    assert review.listing(cfg, "accepted")[0][1] == "accepted"


# --- proposing again -----------------------------------------------------------------------------------------------

def test_a_deferred_proposal_comes_back_after_four_weeks(tmp_path):
    cfg = _cfg(tmp_path)
    proposals.save(cfg, _proposal(status="deferred", live_at=None, decided_at=(NOW - timedelta(days=10)).isoformat()))
    assert proposals.revive(cfg, NOW) == []
    assert proposals.revive(cfg, NOW + timedelta(days=19)) == ["p1"]
    assert proposals.load_all(cfg)[0]["status"] == "pending"


def test_a_fix_that_did_not_work_is_proposed_again_with_the_failure_shown(tmp_path):
    cfg = dataclasses.replace(_cfg(tmp_path), rule_targets=({"agent": "claude_code", "repo": "dots", "path": "rules/"},))
    _seed(cfg, before=(20, 50), after=(19, 50))
    con = connect(cfg)
    con.execute("UPDATE patterns SET category='c', tool_class='edit', signature='file not read', incidents=39, "
                "sessions=30, projects=1, project_list='app 39', agents='claude_code', total_cost=80, score=5, "
                "weekly='0,0,2,3', judge='judge' WHERE pattern_id='pat1'")
    con.close()
    proposals.save(cfg, _proposal())
    prompts: list = []

    def ask(cfg, prompt):
        prompts.append(prompt)
        return {"target": 0, "file_name": "again.md", "title": "Stronger", "text": "Read it. Then Edit.",
                "rationale": "r", "target_reduction": 90, "_model": "fake"}

    dev = tmp_path / "dev" / "dots" / "rules"
    dev.mkdir(parents=True)
    result = proposals.propose(cfg, ask=ask, now=NOW)
    assert result["errors"] == [] and len(result["drafted"]) == 1
    assert "already in place and the numbers did not improve" in prompts[0] and "Read before Edit" in prompts[0]
    assert proposals.propose(cfg, ask=ask, now=NOW)["drafted"] == []  # the new proposal now holds the pattern


def test_a_machine_without_pattern_data_says_so_instead_of_failing(tmp_path):
    cfg = _cfg(tmp_path)
    proposals.save(cfg, _proposal())
    [r] = outcomes.evaluate_all(cfg, NOW)
    assert r["verdict"] == "insufficient data" and "archive host" in r["note"]
