"""The six rules added 2026-10-10: each must fire on what it is for and stay quiet on its look-alikes."""
import json
from importlib.resources import files

import pytest

from agent_lore.config import Config
from agent_lore.db import connect


def _sql(name: str) -> str:
    return files("agent_lore.rules").joinpath(f"{name}.sql").read_text(encoding="utf-8")


@pytest.fixture
def con(tmp_path):
    con = connect(Config(machine="laptop", data_dir=tmp_path, dev_roots=[]))
    yield con
    con.close()


def _session(con, sid="s", agent="claude_code", n_turns=10):
    con.execute("INSERT INTO sessions (sid, agent, n_turns) VALUES (?, ?, ?)", [sid, agent, n_turns])


def _call(con, seq, name, cls, key=None, error=None, result=None, sid="s"):
    con.execute(
        "INSERT INTO tool_calls (sid, call_id, turn_seq, seq, tool_name, tool_class, key_arg, result_text, is_error, error_text)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [sid, f"c{seq}", seq, seq, name, cls, key, result, error is not None, error],
    )


def _turn(con, seq, role, text, sid="s", tokens_out=None):
    con.execute("INSERT INTO turns (sid, seq, role, text, tokens_out) VALUES (?, ?, ?, ?, ?)",
                [sid, seq, role, text, tokens_out])


def _hits(con, rule):
    return [(r[0], r[1], r[2], json.loads(r[4])) for r in con.execute(_sql(rule)).fetchall()]


def test_permission_denied_catches_classifier_hook_and_approval_blocks(con):
    _call(con, 1, "Bash", "shell", "git push --force", "Permission for this action was denied by the Claude Code auto mode classifier.")
    _call(con, 2, "Bash", "shell", "rm -rf x", "PreToolUse:Bash hook error: BLOCKED - recursive-force delete.")
    _call(con, 3, "Bash", "shell", "brew list", "This command requires approval")
    _call(con, 4, "apply_patch", "edit", "m.md", "patch rejected: writing is blocked by read-only sandbox")
    _call(con, 5, "Bash", "shell", "pytest", "exit: 1\nPASS: task waited for dependency")
    _call(con, 6, "Edit", "edit", "/f.py", "The user doesn't want to proceed with this tool use. The tool use was rejected")
    _call(con, 7, "Bash", "shell", "git push", "! [remote rejected] main (permission denied by protected branch)")
    assert [h[1] for h in _hits(con, "permission_denied")] == [1, 2, 3, 4]


def test_interrupt_catches_refused_calls_and_cut_turns_once(con):
    _call(con, 1, "Edit", "edit", "/f.py", "The user doesn't want to proceed with this tool use. The tool use was rejected")
    _call(con, 2, "Bash", "shell", "make", "[Request interrupted by user for tool use]")
    _turn(con, 3, "user", "[Request interrupted by user for tool use]")  # follows call 2; not counted twice
    _turn(con, 4, "user", "[Request interrupted by user]")
    _turn(con, 5, "developer", "<turn_aborted>\nThe previous turn was interrupted on purpose.")
    _turn(con, 6, "assistant", "Response was interrupted by the user")
    _call(con, 7, "apply_patch", "edit", "m.md", "patch rejected: blocked by read-only sandbox; rejected by user approval settings")
    _turn(con, 8, "user", "the build was interrupted by user error earlier, can you look?")
    assert sorted(h[1] for h in _hits(con, "interrupt")) == [1, 2, 4, 5, 6]


def test_rework_needs_five_edits_to_one_real_file(con):
    for i in range(5):
        _call(con, i, "Edit", "edit", "/Users/user/Dev/app/main.py")
    for i in range(5, 9):
        _call(con, i, "Edit", "edit", "/Users/user/Dev/app/util.py")
    for i in range(9, 15):
        _call(con, i, "Write", "edit", "/private/tmp/claude-501/x/scratchpad/notes.md")
    for i in range(15, 21):
        _call(con, i, "write", "edit", "C:\\Users\\user\\AppData\\Local\\Temp\\t.txt")
    for i in range(21, 26):
        _call(con, i, "Read", "read", "/Users/user/Dev/app/main.py")
    hits = _hits(con, "rework")
    assert [(h[1], h[2], h[3]["file"], h[3]["edits"]) for h in hits] == [(0, 4, "/Users/user/Dev/app/main.py", 5)]


def test_subagent_limit_catches_failures_timeouts_and_usage_limits(con):
    _call(con, 1, "Task", "subagent", "research", result="Error: You've hit your usage limit. Switch to a different model.")
    _call(con, 2, "wait_agent", "subagent", None, result='{"message":"Wait timed out.","timed_out":true}')
    _call(con, 3, "Agent", "subagent", "review", error="Agent crashed")
    _call(con, 4, "Agent", "subagent", "research",
          result="## Findings: separating private data\n\nResearch via WebSearch and WebFetch; one thread was rate-limited so I used a mirror.")
    _call(con, 5, "Bash", "shell", "curl", error="429 rate limit")
    assert [h[1] for h in _hits(con, "subagent_limit")] == [1, 2, 3]


def test_token_hog_is_the_agents_top_percent_and_at_least_4000(con):
    _session(con)
    _session(con, "g", agent="grok")
    for i in range(200):
        _turn(con, i, "assistant", "ok", tokens_out=100)
    _turn(con, 200, "assistant", "long", tokens_out=9000)
    _turn(con, 201, "assistant", "long", tokens_out=3000)
    _turn(con, 0, "assistant", "no tokens", sid="g")
    hits = _hits(con, "token_hog")
    assert [(h[0], h[1]) for h in hits] == [("s", 200)]


def test_long_session_needs_two_compactions_or_1000_turns(con):
    _session(con, "a", n_turns=300)
    _turn(con, 10, "user", "This session is being continued from a previous conversation that ran out of context.", sid="a")
    _turn(con, 90, "user", "This session is being continued from a previous conversation that ran out of context.", sid="a")
    _session(con, "b", agent="cursor", n_turns=200)
    _turn(con, 50, "user", "Your conversation was summarized due to context constraints.", sid="b")
    _session(con, "c", n_turns=1200)
    _session(con, "d", n_turns=40)
    _turn(con, 5, "user", "can you explain why this session is being continued from a previous conversation?", sid="d")
    hits = sorted(_hits(con, "long_session"))
    assert [(h[0], h[1], h[3]["compactions"]) for h in hits] == [("a", 90, 2), ("c", 1199, 0)]
