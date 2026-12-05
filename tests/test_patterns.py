from datetime import datetime, timedelta, timezone

from agent_lore import patterns, report
from agent_lore.config import Config
from agent_lore.db import connect
from agent_lore.judge.pipeline import PROMPT_VERSION, ensure_schema

NOW = datetime(2026, 10, 12, 12, tzinfo=timezone.utc)
RM = "PreToolUse:Bash hook error: BLOCKED - recursive-force delete. The agent never runs `rm -rf`.\n  segment: x"


def test_signature_drops_what_varies():
    assert patterns.signature(RM, "permission_denied") == "blocked - recursive-force delete. the agent never runs <q>."
    assert patterns.signature("/Users/a/x.py does not exist.", "r") == patterns.signature("C:\\w\\y.py does not exist.", "r")
    assert patterns.signature("Exit code 1\n\x1b[31mcat: illegal option -- A\x1b[0m", "r") == "cat: illegal option -- a"
    assert patterns.signature("Traceback (most recent call last):\n  File x\nKeyError: 'sid'", "r") == "keyerror: <q>"
    gemini = "Created At: 2026-10-17T10:32:35-06:00\nCompleted At: 2026-10-17T10:32:35-06:00\n" \
             "Encountered error in step execution: failed to read file: stat /w/a/x.go: no such file or directory"
    assert patterns.signature(gemini, "r") == "failed to read file: stat <path>: no such file or directory"
    assert patterns.signature("This Bash command contains multiple operations. The following part requires approval: "
                              "xargs rm", "r") == ("this bash command contains multiple operations. "
                                                   "the following part requires approval")
    codex = ('Script failed\nWall time 7.5 seconds\nOutput:\n\nScript error:\nexec_command failed for `git push`: '
             'CreateProcess { message: "Rejected(\\"This action was rejected due to unacceptable risk.\\\\nReason: x')
    assert patterns.signature(codex, "r") == "rejected: this action was rejected due to unacceptable risk"
    assert patterns.signature("Script failed\nOutput:\n\nScript error:\nwrite_stdin failed: stdin is closed", "r") == (
        "write_stdin failed: stdin is closed")
    assert patterns.signature(None, "user_correction") == "(user_correction)"
    assert patterns.signature("Exit code 1", "tool_error") == patterns.signature("exit code: 2", "tool_error") == "(tool_error)"


def _cfg(tmp_path):
    return Config(machine="archive-host", data_dir=tmp_path, dev_roots=[], judge_model="m")


def _seed(cfg, incidents):
    """incidents: (flag_id, sid, project, days_ago, error, category, cost, p)"""
    con = connect(cfg)
    ensure_schema(con)
    for flag_id, sid, project, days_ago, error, category, cost, p in incidents:
        ended = (NOW - timedelta(days=days_ago)).isoformat()
        con.execute("INSERT OR IGNORE INTO sessions (sid, agent, machine, project, ended_at) "
                    "VALUES (?, 'claude_code', 'laptop', ?, ?)", [sid, project, ended])
        turn = 3 + 10 * int(flag_id[1:])  # every flag its own moment; overlapping flags would count once
        con.execute("INSERT INTO flags VALUES (?, 'permission_denied', ?, ?, ?, 2, '{}', ?)", [flag_id, sid, turn, turn, NOW])
        con.execute("INSERT INTO tool_calls (sid, call_id, turn_seq, seq, tool_name, tool_class, is_error, error_text) "
                    "VALUES (?, ?, ?, 0, 'Bash', 'shell', true, ?)", [sid, flag_id, turn, error])
        con.execute("INSERT INTO incidents (flag_id, judge, prompt_version, confirmed_p, category, cost, confirmed) "
                    "VALUES (?, 'm', ?, ?, ?, ?, ?)", [flag_id, PROMPT_VERSION, p, category, cost, p >= 0.5])
    con.close()


def test_build_groups_across_projects_and_skips_unconfirmed(tmp_path):
    cfg = _cfg(tmp_path)
    _seed(cfg, [
        ("f1", "s1", "alpha", 1, RM, "ignored-rule", 2, 0.9),
        ("f2", "s2", "beta", 9, RM.replace("segment: x", "segment: y"), "ignored-rule", 3, 0.8),
        ("f3", "s2", "beta", 9, RM, "ignored-rule", 3, 0.7),
        ("f4", "s3", "alpha", 2, "/tmp/a/b does not exist.", "wrong-assumption", 1, 0.9),
        ("f5", "s4", "alpha", 2, RM, "ignored-rule", 5, 0.1),  # the judge said no
    ])
    assert patterns.build(cfg, now=NOW) == {"incidents": 4, "patterns": 2, "repeating": 1}
    con = connect(cfg)
    rm = con.execute("SELECT incidents, sessions, projects, project_list, total_cost, weekly FROM patterns "
                     "WHERE category = 'ignored-rule'").fetchone()
    assert rm == (3, 2, 2, "beta 2, alpha 1", 8, "0,0,2,1")
    assert con.execute("SELECT count(*) FROM pattern_incidents").fetchone()[0] == 4
    top = patterns.top(con)
    con.close()
    assert [t[1] for t in top] == ["ignored-rule"]  # single-session patterns stay out of the top list
    assert patterns.build(cfg, now=NOW)["patterns"] == 2  # rebuilt, not appended


def test_report_lists_top_patterns(tmp_path):
    cfg = _cfg(tmp_path)
    _seed(cfg, [("f1", "s1", "alpha", 1, RM, "ignored-rule", 2, 0.9), ("f2", "s2", "beta", 3, RM, "ignored-rule", 2, 0.9)])
    con = connect(cfg)
    assert patterns.top(con) == []  # no table yet
    con.close()
    assert "Patterns: none yet" in report.build(cfg, now=NOW)
    patterns.build(cfg, now=NOW)
    text = report.build(cfg, now=NOW)
    assert "## Top patterns" in text and "recursive-force delete" in text


def test_no_judge_no_patterns(tmp_path):
    assert patterns.build(Config(machine="archive-host", data_dir=tmp_path, dev_roots=[]))["patterns"] == 0
