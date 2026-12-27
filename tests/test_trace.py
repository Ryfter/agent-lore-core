import json
import os
import subprocess

import pytest

from agent_lore.config import Config
from agent_lore.db import connect
from agent_lore.trace import trace

T0 = "2026-10-01T10:00:00+00:00"
T1 = "2026-10-02T10:00:00+00:00"


def git(repo, *args, when=T0):
    env = dict(os.environ, GIT_AUTHOR_DATE=when, GIT_COMMITTER_DATE=when,
               GIT_AUTHOR_NAME="a", GIT_AUTHOR_EMAIL="a@example.com",
               GIT_COMMITTER_NAME="a", GIT_COMMITTER_EMAIL="a@example.com")
    return subprocess.run(["git", "-C", str(repo), *args], env=env, check=True,
                          capture_output=True, text=True).stdout.strip()


def commit(repo, path, text, message, when):
    target = repo / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    git(repo, "add", path)
    git(repo, "commit", "-qm", message, when=when)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def world(tmp_path):
    repo = tmp_path / "demo"
    repo.mkdir()
    git(repo, "init", "-q")
    bad = commit(repo, "src/app.py", "def half(n):\n    return n / 3\n", "feat: add half", T0)
    commit(repo, "src/app.py", "def half(n):\n    return n / 2\n", "fix: half divides by two", T1)
    cfg = Config(machine="m", data_dir=tmp_path / "data", dev_roots=[])
    return cfg, repo, bad


def add_session(cfg, sid, calls, project="demo"):
    con = connect(cfg)
    con.execute("INSERT INTO sessions (sid, agent, project) VALUES (?, 'claude_code', ?)", [sid, project])
    for seq, (tool_class, key_arg, result, ts) in enumerate(calls):
        con.execute("INSERT INTO turns (sid, seq, ts) VALUES (?, ?, ?)", [sid, seq, ts])
        con.execute(
            "INSERT INTO tool_calls (sid, call_id, turn_seq, seq, tool_class, key_arg, input_json, result_text) "
            "VALUES (?, ?, ?, 0, ?, ?, ?, ?)",
            [sid, f"c{seq}", seq, tool_class, key_arg, json.dumps({"arg": key_arg}), result])
    con.close()


def test_finds_introducing_commit_without_any_session(world):
    cfg, repo, bad = world
    [bug] = trace(cfg, repo)
    assert bug["introduced"] == bad
    assert bug["evidence"] == "none"
    assert bug["files"] == ["src/app.py"]


def test_commit_output_is_the_strongest_link(world):
    cfg, repo, bad = world
    add_session(cfg, "s1", [("shell", "git commit -qm x && git log --oneline -1", f"{bad[:7]} feat: add half", T0)])
    [bug] = trace(cfg, repo)
    assert (bug["evidence"], bug["sid"]) == ("commit", "s1")


def test_a_later_log_listing_the_old_sha_is_not_a_commit_link(world):
    cfg, repo, bad = world
    add_session(cfg, "s1", [("shell", "git commit -qm y && git log -5", f"{bad[:7]} feat: add half", T1)])
    [bug] = trace(cfg, repo)
    assert bug["evidence"] != "commit"


def test_an_edit_before_the_commit_links_and_reports_whether_tests_ran(world):
    cfg, repo, _ = world
    add_session(cfg, "s2", [
        ("shell", "uv run pytest -q", "1 passed", "2026-10-01T09:00:00Z"),
        ("edit", "C:\\Dev\\demo\\src\\app.py", "ok", "2026-10-01T09:30:00Z"),
    ])
    [bug] = trace(cfg, repo)
    assert (bug["evidence"], bug["sid"], bug["tested_after_edit"]) == ("edit", "s2", False)


def test_other_projects_are_never_linked(world):
    cfg, repo, bad = world
    add_session(cfg, "s3", [("edit", "/x/other/src/app.py", "ok", "2026-10-01T09:30:00Z")], project="other")
    [bug] = trace(cfg, repo)
    assert bug["evidence"] == "none"


def test_a_session_started_in_a_parent_folder_is_still_found(world):
    cfg, repo, bad = world
    add_session(cfg, "s4", [("shell", "git commit -qm x", f"[main {bad[:7]}] feat: add half", T0)], project="Dev")
    [bug] = trace(cfg, repo)
    assert (bug["evidence"], bug["sid"]) == ("commit", "s4")


def test_another_projects_edit_counts_only_with_the_repo_in_the_path(world):
    cfg, repo, _ = world
    add_session(cfg, "s5", [("edit", "D:\\Dev\\demo-wt\\src\\app.py", "ok", "2026-10-01T09:30:00Z")], project="Dev")
    [bug] = trace(cfg, repo)
    assert (bug["evidence"], bug["sid"]) == ("edit", "s5")


@pytest.mark.parametrize("command", ["pwsh scripts/test-sync-lib.ps1", "Invoke-Pester", "python scripts/test_wire.py",
                                     "bash tools/test_watchdog.sh", "pwsh -File scripts/test-all.ps1"])
def test_script_style_test_runs_count_as_testing(world, command):
    cfg, repo, _ = world
    add_session(cfg, "s6", [("edit", "/d/demo/src/app.py", "ok", "2026-10-01T09:00:00Z"),
                            ("shell", command, "ok", "2026-10-01T09:30:00Z")])
    [bug] = trace(cfg, repo)
    assert bug["tested_after_edit"] is True


def test_a_document_that_mentions_the_path_is_not_an_edit_of_it(world):
    cfg, repo, _ = world
    add_session(cfg, "s7", [("edit", "/d/demo/docs/plan.md", "see /demo/src/app.py", "2026-10-01T09:00:00Z")])
    [bug] = trace(cfg, repo)
    assert bug["evidence"] != "edit"


def test_another_repositorys_commit_with_the_same_subject_is_not_a_link(world):
    cfg, repo, _ = world
    add_session(cfg, "s8", [("shell", 'git commit -m "feat: add half"', "ok", T0)], project="other")
    [bug] = trace(cfg, repo)
    assert bug["evidence"] == "none"


def test_adding_a_test_file_is_not_running_tests(world):
    cfg, repo, _ = world
    add_session(cfg, "s9", [("edit", "/d/demo/src/app.py", "ok", "2026-10-01T09:00:00Z"),
                            ("shell", "git add tests/test_app.py && git status", "ok", "2026-10-01T09:30:00Z")])
    [bug] = trace(cfg, repo)
    assert bug["tested_after_edit"] is False
