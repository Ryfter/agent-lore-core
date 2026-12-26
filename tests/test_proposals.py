import dataclasses
import json
import subprocess
from datetime import datetime, timezone

import pytest

from agent_lore import patterns, proposals, review
from agent_lore.config import Config
from agent_lore.db import connect
from agent_lore.judge.pipeline import PROMPT_VERSION, ensure_schema

NOW = datetime(2026, 10, 13, 12, tzinfo=timezone.utc)
RM = "PreToolUse:Bash hook error: BLOCKED - recursive-force delete. The agent never runs `rm -rf`."


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def _setup(tmp_path, **kw):
    dev = tmp_path / "dev"
    rules = dev / "dots" / "rules"
    rules.mkdir(parents=True)
    (rules / "scheduling.md").write_text("# Scheduling\n\nA bare time means the next one.\n")
    (rules / "TEMPLATE.md").write_text("# template\n")
    app = dev / "app"
    app.mkdir()
    (app / "CLAUDE.md").write_text("@AGENTS.md\n")
    (app / "AGENTS.md").write_text("# app\n")
    for repo in (dev / "dots", app):
        _git(repo, "init", "-q", "-b", "main")
        _git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "add", ".")
        _git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "init")
    cfg = Config(machine="m", data_dir=tmp_path / "data", dev_roots=[str(dev)], judge_model="judge",
                 rule_targets=({"agent": "claude_code", "repo": "dots", "path": "rules/"},), **kw)
    con = connect(cfg)
    ensure_schema(con)
    for i, project in enumerate(["app", "app", "other"]):
        sid = f"s{i}"
        con.execute("INSERT INTO sessions (sid, agent, machine, project, ended_at) VALUES (?, 'claude_code', 'm', ?, ?)",
                    [sid, project, NOW.isoformat()])
        con.execute("INSERT INTO turns (sid, seq, role, text) VALUES (?, 3, 'assistant', 'cleaning up')", [sid])
        con.execute("INSERT INTO flags VALUES (?, 'permission_denied', ?, 3, 3, 2, '{}', ?)", [f"f{i}", sid, NOW])
        con.execute("INSERT INTO tool_calls (sid, call_id, turn_seq, seq, tool_name, tool_class, key_arg, is_error, "
                    "error_text) VALUES (?, 'c', 3, 0, 'Bash', 'shell', 'rm -rf $S', true, ?)", [sid, RM])
        con.execute("INSERT INTO incidents (flag_id, judge, prompt_version, confirmed_p, category, cost, confirmed) "
                    "VALUES (?, 'judge', ?, 0.9, 'ignored-rule', 2, true)", [f"f{i}", PROMPT_VERSION])
    con.close()
    patterns.build(cfg, now=NOW)
    con = connect(cfg)
    pid = con.execute("SELECT pattern_id FROM patterns").fetchone()[0]
    con.close()
    return cfg, dev, pid


def _ask(answer, prompts=None):
    def ask(cfg, prompt):
        if prompts is not None:
            prompts.append(prompt)
        return {**answer, "_model": "fake"}
    return ask


GOOD = {"target": 0, "file_name": "destructive-deletes.md", "title": "Never rm -rf",
        "text": "Leave scratch folders; hand other deletes to the user.", "rationale": "Agents retry it.",
        "target_reduction": 80}


def test_candidates_are_only_files_the_agent_loads(tmp_path):
    cfg, dev, _ = _setup(tmp_path)
    got = [(t.repo, t.path, t.scope) for t in proposals.candidates(cfg, ["claude_code"], ["app", "missing"])]
    # the rules folder, its files but not TEMPLATE.md, and app's AGENTS.md (its CLAUDE.md only points there)
    assert got == [("dots", "rules/", "global"), ("dots", "rules/scheduling.md", "global"),
                   ("app", "AGENTS.md", "project")]
    assert [t.path for t in proposals.candidates(cfg, ["codex"], ["app"])] == ["AGENTS.md"]  # no global for codex


def test_propose_drafts_once_per_pattern_and_review_accepts_to_a_branch(tmp_path):
    cfg, dev, pid = _setup(tmp_path)
    prompts: list = []
    result = proposals.propose(cfg, ask=_ask(GOOD, prompts), now=NOW)
    assert result["errors"] == [] and len(result["drafted"]) == 1
    assert "recursive-force delete" in prompts[0] and "[0] dots/rules/" in prompts[0]
    assert proposals.propose(cfg, ask=_ask(GOOD), now=NOW)["drafted"] == []  # already proposed
    prop = proposals.load_all(cfg)[0]
    assert prop["target"]["path"] == "rules/destructive-deletes.md" and prop["status"] == "pending"
    assert "+Leave scratch folders" in review.show(cfg, prop["id"])

    dots = dev / "dots"
    (dots / "rules" / "scheduling.md").write_text("# Scheduling\n\nuncommitted edit\n")  # the user's work in progress
    out = review.accept(cfg, prop["id"][:6], now=NOW)
    assert out["branch"] == f"agent-lore/{prop['id']}" and out["base"] == "main" and not out["pushed"]
    assert (dots / "rules" / "scheduling.md").read_text() == "# Scheduling\n\nuncommitted edit\n"  # untouched
    assert not (dots / "rules" / "destructive-deletes.md").exists()  # only on the branch
    shown = subprocess.run(["git", "-C", str(dots), "show", f"{out['branch']}:rules/destructive-deletes.md"],
                           capture_output=True, text=True, check=True).stdout
    assert shown.startswith("# Never rm -rf\n")
    head = subprocess.run(["git", "-C", str(dots), "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True,
                          text=True).stdout.strip()
    assert head == "main"
    assert proposals.load_all(cfg)[0]["status"] == "accepted"
    with pytest.raises(SystemExit):
        review.accept(cfg, prop["id"])


def test_append_to_an_existing_file_and_reject_needs_a_reason(tmp_path):
    cfg, dev, pid = _setup(tmp_path)
    proposals.draft(cfg, pid, ask=_ask({**GOOD, "target": 2, "file_name": ""}), now=NOW)
    prop = proposals.load_all(cfg)[0]
    assert prop["target"] == {"repo": "app", "path": "AGENTS.md", "scope": "project", "agents": ["claude_code"]}
    assert proposals.new_content(prop, "# app\n") == "# app\n\n## Never rm -rf\n\nLeave scratch folders; hand other deletes to the user.\n"
    with pytest.raises(SystemExit):
        review.decide(cfg, prop["id"], "rejected")
    review.decide(cfg, prop["id"], "rejected", "too broad")
    assert proposals.load_all(cfg)[0]["reason"] == "too broad"


def test_model_picks_outside_the_list_are_refused(tmp_path):
    cfg, _, pid = _setup(tmp_path)
    for bad in ({**GOOD, "target": 9}, {**GOOD, "file_name": "../escape.md"}):
        with pytest.raises(ValueError):
            proposals.draft(cfg, pid, ask=_ask(bad), now=NOW)
    assert proposals.load_all(cfg) == []


def test_weekly_cap(tmp_path):
    cfg, _, _ = _setup(tmp_path, proposals_per_week=0)
    assert proposals.propose(cfg, ask=_ask(GOOD), now=NOW)["drafted"] == []


def test_fetch_keeps_local_decisions(tmp_path):
    cfg, _, pid = _setup(tmp_path, archive_host="h", archive_host_dir="E:/data")
    proposals.draft(cfg, pid, ask=_ask(GOOD), now=NOW)
    mine = proposals.load_all(cfg)[0]
    mine["status"] = "rejected"
    proposals.save(cfg, mine)
    remote = {**mine, "status": "pending"}
    other = {**mine, "id": "zz", "status": "pending"}

    def fake_scp(cmd, check):
        assert cmd[-2] == "h:E:/data/proposals/*.json"
        for p in (remote, other):
            open(f"{cmd[-1]}/{p['id']}.json", "w").write(json.dumps(p))

    assert review.fetch(cfg, run=fake_scp) == {"fetched": 1}
    assert {p["id"]: p["status"] for p in proposals.load_all(cfg)} == {mine["id"]: "rejected", "zz": "pending"}


def test_no_model_is_a_no_op(tmp_path):
    cfg, _, _ = _setup(tmp_path)
    cfg = dataclasses.replace(cfg, judge_model="")
    assert proposals.propose(cfg, ask=_ask(GOOD), now=NOW)["drafted"] == []


def test_report_lists_pending_proposals(tmp_path):
    from agent_lore.report import _proposals
    cfg, _, pid = _setup(tmp_path)
    assert _proposals(cfg)[0].startswith("Proposals: none yet")
    proposals.draft(cfg, pid, ask=_ask(GOOD), now=NOW)
    out = "\n".join(_proposals(cfg))
    assert "1 pending, 0 decided" in out and "dots/rules/destructive-deletes.md" in out


def test_stale_patterns_and_idle_projects_are_skipped(tmp_path):
    cfg, _, pid = _setup(tmp_path)
    later = datetime(2026, 12, 1, tzinfo=timezone.utc)  # every incident is now older than the 4-week window
    patterns.build(cfg, now=later)
    assert proposals.propose(cfg, ask=_ask(GOOD), now=later)["drafted"] == []
    prompts: list = []
    proposals.draft(cfg, pid, ask=_ask({**GOOD, "target": 0}, prompts), now=later)  # explicit --pattern still works
    assert "AGENTS.md" not in prompts[0]  # app has had no sessions lately, so its file isn't offered


def test_propose_loads_the_draft_model_with_the_judges_context_and_unloads_it(tmp_path):
    cfg, _, _ = _setup(tmp_path, judge_load=True, draft_model="drafter")
    calls: list = []

    def lms(*args):
        calls.append(args[:2])
        return "[]"
    assert len(proposals.propose(cfg, ask=_ask(GOOD), now=NOW, lms=lms)["drafted"]) == 1
    assert calls == [("ps", "--json"), ("load", "drafter"), ("unload", "drafter")]
    calls.clear()
    proposals.propose(cfg, ask=_ask(GOOD), now=NOW, lms=lms)  # nothing new to draft: no load
    assert calls == []


def test_report_shows_judging_coverage_by_week(tmp_path):
    from agent_lore.report import _coverage
    cfg, _, _ = _setup(tmp_path)
    cfg = dataclasses.replace(cfg, judge_model="judge")
    con = connect(cfg)
    con.execute("INSERT INTO flags VALUES ('u0', 'tool_error', 's0', 3, 3, 2, '{}', ?)", [NOW])  # not judged
    out = "\n".join(_coverage(cfg, con, NOW))
    assert "| 2026-W42 | 4 | 3 | 75% |" in out


def test_show_lists_the_example_sessions(tmp_path):
    cfg, _, pid = _setup(tmp_path)
    proposals.draft(cfg, pid, ask=_ask(GOOD), now=NOW)
    shown = review.show(cfg, proposals.load_all(cfg)[0]["id"])
    assert "example : s" in shown and "turns 3-3" in shown


def test_a_design_proposal_has_no_target_and_accepting_it_writes_nothing(tmp_path):
    cfg, dev, pid = _setup(tmp_path)
    prompts: list = []
    design = {**GOOD, "kind": "design", "title": "Guard runs soft-rm", "text": "The hook moves the target itself."}
    proposals.draft(cfg, pid, ask=_ask(design, prompts), now=NOW)
    assert 'kind "design"' in prompts[0]
    prop = proposals.load_all(cfg)[0]
    assert prop["kind"] == "design" and prop["target"]["path"] == "" and prop["target"]["scope"] == "design"
    assert "design (never applied automatically" in review.show(cfg, prop["id"])
    assert review.listing(cfg)[0][4] == "design"
    out = review.accept(cfg, prop["id"])
    assert out["kind"] == "design" and "review live" in out["next"]
    assert proposals.load_all(cfg)[0]["status"] == "accepted" and "branch" not in proposals.load_all(cfg)[0]
    assert not any(b for b in subprocess.run(["git", "-C", str(dev / "dots"), "branch", "--list", "agent-lore/*"],
                                             capture_output=True, text=True).stdout.split())


def test_a_design_needs_no_instruction_file(tmp_path):
    cfg, _, pid = _setup(tmp_path)
    cfg = dataclasses.replace(cfg, rule_targets=(), dev_roots=[])  # nowhere to write a rule
    design = {**GOOD, "kind": "design"}
    assert proposals.draft(cfg, pid, ask=_ask(design), now=NOW)["kind"] == "design"
    with pytest.raises(ValueError):
        proposals.draft(cfg, pid, ask=_ask({**GOOD, "kind": "rule"}), now=NOW)
    with pytest.raises(ValueError):
        proposals.draft(cfg, pid, ask=_ask({**GOOD, "kind": "hook"}), now=NOW)


@pytest.mark.parametrize("push, hook", [(True, False), (False, True)])
def test_a_failed_push_or_hook_never_blocks_a_retry(tmp_path, push, hook):
    cfg, dev, pid = _setup(tmp_path)
    proposals.propose(cfg, ask=_ask(GOOD), now=NOW)
    prop = proposals.load_all(cfg)[0]
    repo = dev / "dots"
    if hook:
        script = repo / ".git" / "hooks" / "post-checkout"
        script.write_text("#!/bin/sh\nexit 1\n")
        script.chmod(0o755)
        with pytest.raises(SystemExit):
            review.accept(cfg, prop["id"], now=NOW)
        script.unlink()
    out = review.accept(cfg, prop["id"], push=push, now=NOW)  # there is no remote, so the push fails
    assert out["pushed"] is False and out["commit"]
    assert ("push failed" in out.get("next", "")) == push


def test_a_failed_accept_leaves_other_worktrees_alone(tmp_path):
    cfg, dev, pid = _setup(tmp_path)
    proposals.propose(cfg, ask=_ask(GOOD), now=NOW)
    prop = proposals.load_all(cfg)[0]
    repo = dev / "dots"
    mine = tmp_path / "mine"
    _git(repo, "worktree", "add", "-q", "-b", "mine", str(mine))
    (mine / "staged.txt").write_text("staged\n")
    _git(mine, "add", "staged.txt")
    mine.rename(tmp_path / "unplugged")  # a drive that is not mounted right now
    hook = repo / ".git" / "hooks" / "pre-commit"
    hook.write_text("#!/bin/sh\nexit 1\n")
    hook.chmod(0o755)
    with pytest.raises(SystemExit):
        review.accept(cfg, prop["id"], now=NOW)
    (tmp_path / "unplugged").rename(mine)
    status = subprocess.run(["git", "-C", str(mine), "status", "--short"], capture_output=True, text=True, check=True)
    assert "A  staged.txt" in status.stdout
    hook.unlink()
    assert review.accept(cfg, prop["id"], now=NOW)["commit"]


def test_accept_never_touches_a_branch_it_did_not_make(tmp_path):
    cfg, dev, pid = _setup(tmp_path)
    proposals.propose(cfg, ask=_ask(GOOD), now=NOW)
    prop = proposals.load_all(cfg)[0]
    _git(dev / "dots", "branch", f"agent-lore/{prop['id']}")
    with pytest.raises(SystemExit, match="already exists"):
        review.accept(cfg, prop["id"], now=NOW)
    _git(dev / "dots", "rev-parse", "--verify", f"agent-lore/{prop['id']}")
