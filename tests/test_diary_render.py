import json
from datetime import timedelta, timezone

import pytest

from agent_lore.config import Config
from agent_lore.db import connect
from agent_lore.diary_render import diary_dir, render
from tests.diary_seed import seed

TZ = timezone(timedelta(hours=-7))


@pytest.fixture
def cfg(tmp_path):
    return Config(machine="host", data_dir=tmp_path, dev_roots=[])


def _put(con, sid, day, summary, agent="claude_code", machine="laptop", native="abc", model="m",
         first=None, last=None):
    con.execute(
        """INSERT INTO diary (sid, day, agent, machine, native_id, raw_path, input_hash, model, summary,
                              first_at, last_at, written_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        [sid, day, agent, machine, native, sid, "h", model, json.dumps(summary), first, last, "2026-12-21T08:00:00Z"])


def _text(cfg, day):
    return (diary_dir(cfg) / f"{day}.md").read_text(encoding="utf-8")


def test_entry_has_time_session_and_reopen_line(cfg):
    seed(cfg, "s", [("2026-12-20T17:00:00Z", "user", "hi")], native="abc")
    seed(cfg, "cur", [("2026-12-20T17:15:00Z", "user", "hi")], agent="cursor", native="cur", project="tools")
    seed(cfg, "cx", [("2026-12-19T18:00:00Z", "user", "hi")], agent="codex", native="cdef", project="other")
    con = connect(cfg)
    _put(con, "s", "2026-12-20",
         {"title": "Fix login", "did": "it — ok", "decided": "", "left_open": ""},
         native="abc", first="2026-12-20T17:00:00Z", last="2026-12-20T17:30:00Z")
    _put(con, "cur", "2026-12-20", {"title": "Skip", "did": "noted", "decided": "", "left_open": ""},
         agent="cursor", native="cur", first="2026-12-20T17:15:00Z", last="2026-12-20T17:15:00Z")
    _put(con, "cx", "2026-12-19",
         {"title": "Across noon", "did": "spanned", "decided": "ship it", "left_open": "docs"},
         agent="codex", native="cdef", first="2026-12-19T18:00:00Z", last="2026-12-19T20:00:00Z")
    render(con, diary_dir(cfg), TZ)
    con.close()
    text = _text(cfg, "2026-12-20")
    assert "## proj: Fix login" in text
    assert "10:00-10:30 AM, laptop, claude-code, session abc" in text
    assert "Reopen (on laptop, in /w/proj): claude --resume abc" in text
    assert "- Did: it — ok" in text
    assert "Decided" not in text and "Left open" not in text
    assert "10:15 AM, laptop, cursor, session cur" in text
    assert text.count("Reopen (") == 1
    assert text.index("## proj: Fix login") < text.index("## tools: Skip")
    other = _text(cfg, "2026-12-19")
    assert "11:00 AM-1:00 PM, laptop, codex, session cdef" in other
    assert "Reopen (on laptop, in /w/other): codex resume cdef" in other
    assert "- Decided: ship it" in other and "- Left open: docs" in other


def test_front_matter_and_scrubbed_utf8(cfg):
    token = "ghp_" + "x" * 36
    seed(cfg, "s", [("2026-12-20T17:00:00Z", "user", "hi")], native="abc")
    con = connect(cfg)
    _put(con, "s", "2026-12-20",
         {"title": f"Touché {token}", "did": "kept é", "decided": "", "left_open": ""},
         native="abc", model="qwen", first="2026-12-20T17:00:00Z", last="2026-12-20T17:30:00Z")
    render(con, diary_dir(cfg), TZ)
    con.close()
    path = diary_dir(cfg) / "2026-12-20.md"
    text = path.read_text(encoding="utf-8")
    assert "é" in text and "ghp_" not in text and "[REDACTED]" in text
    assert "é".encode() in path.read_bytes()
    assert "restricted: true" in text and "data_class: personal" in text
    assert "id: agent-lore:diary:2026-12-20" in text
    assert 'machines: ["laptop"]' in text
    assert 'agents: ["claude_code"]' in text
    assert 'models: ["qwen"]' in text
    assert 'projects: ["proj"]' in text


def test_hidden_session_removes_its_day_file_only(cfg):
    seed(cfg, "s", [("2026-12-20T17:00:00Z", "user", "hi")], native="abc")
    seed(cfg, "t", [("2026-12-19T17:00:00Z", "user", "hi")], native="tdef")
    con = connect(cfg)
    _put(con, "s", "2026-12-20", {"title": "Gone", "did": "x", "decided": "", "left_open": ""}, native="abc",
         first="2026-12-20T17:00:00Z", last="2026-12-20T17:30:00Z")
    _put(con, "t", "2026-12-19", {"title": "Stays", "did": "y", "decided": "", "left_open": ""}, native="tdef",
         first="2026-12-19T17:00:00Z", last="2026-12-19T17:30:00Z")
    out = diary_dir(cfg)
    render(con, out, TZ)
    (out / "notes.md").write_text("keep\n", encoding="utf-8")
    con.execute("DELETE FROM sessions WHERE sid = 's'")
    render(con, out, TZ)
    con.close()
    assert not (out / "2026-12-20.md").exists()
    assert "## proj: Stays" in (out / "2026-12-19.md").read_text(encoding="utf-8")
    assert (out / "notes.md").read_text(encoding="utf-8") == "keep\n"


def test_day_file_survives_an_empty_table(cfg):
    seed(cfg, "s", [("2026-12-20T17:00:00Z", "user", "hi")], native="abc")
    con = connect(cfg)
    _put(con, "s", "2026-12-20", {"title": "Keep me", "did": "x", "decided": "", "left_open": ""}, native="abc",
         first="2026-12-20T17:00:00Z", last="2026-12-20T17:10:00Z")
    out = diary_dir(cfg)
    render(con, out, TZ)
    (out / "notes.md").write_text("keep\n", encoding="utf-8")
    kept = (out / "2026-12-20.md").read_text(encoding="utf-8")
    con.execute("DELETE FROM diary")
    render(con, out, TZ)
    assert (out / "2026-12-20.md").read_text(encoding="utf-8") == kept
    assert (out / "notes.md").read_text(encoding="utf-8") == "keep\n"
    render(con, out, TZ, emptied={"2026-12-20"})
    con.close()
    assert not (out / "2026-12-20.md").exists()
    assert (out / "notes.md").read_text(encoding="utf-8") == "keep\n"


def test_one_shot_and_failed_entries(cfg):
    seed(cfg, "bad", [("2026-12-20T17:00:00Z", "user", "broke")], native="badid")
    seed(cfg, "once", [("2026-12-20T16:00:00Z", "user", "ping")], native="onceid")
    seed(cfg, "twice", [("2026-12-20T16:30:00Z", "user", "pong")], native="twiceid")
    seed(cfg, "side", [("2026-12-20T17:00:00Z", "user", "hi")], native="sideid", project="side")
    con = connect(cfg)
    _put(con, "bad", "2026-12-20", {"failed": "line one\nline two"}, native="badid",
         first="2026-12-20T17:00:00Z", last="2026-12-20T17:05:00Z")
    _put(con, "once", "2026-12-20", {"one_shot": "ping\nthe box"}, native="onceid", model="",
         first="2026-12-20T16:00:00Z", last="2026-12-20T16:00:00Z")
    _put(con, "twice", "2026-12-20", {"one_shot": "second job"}, native="twiceid", model="",
         first="2026-12-20T16:30:00Z", last="2026-12-20T16:30:00Z")
    _put(con, "side", "2026-12-20", {"title": "Other", "did": "elsewhere", "decided": "", "left_open": ""},
         native="sideid", first="2026-12-20T17:00:00Z", last="2026-12-20T17:20:00Z")
    render(con, diary_dir(cfg), TZ)
    con.close()
    text = _text(cfg, "2026-12-20")
    assert "## proj: summary not written" in text
    assert "line one line two" in text and "line one\nline two" not in text
    assert "10:00-10:05 AM, laptop, claude-code, session badid" in text
    assert "Reopen (on laptop, in /w/proj): claude --resume badid" in text
    assert text.count("## proj: one-line jobs") == 1
    assert "- ping the box (laptop, claude-code, session onceid)" in text
    assert "- second job (laptop, claude-code, session twiceid)" in text
    assert text.index("summary not written") < text.index("one-line jobs")
    assert text.index("ping the box") < text.index("second job")
    assert text.index("one-line jobs") < text.index("## side: Other")


def test_a_day_file_that_cannot_be_written_does_not_stop_the_others(cfg):
    seed(cfg, "a", [("2026-12-19T17:00:00Z", "user", "hi")])
    seed(cfg, "b", [("2026-12-20T17:00:00Z", "user", "hi")])
    con = connect(cfg)
    for sid, day in (("a", "2026-12-19"), ("b", "2026-12-20")):
        _put(con, sid, day, {"title": "T", "did": "d", "decided": "", "left_open": ""})
    (diary_dir(cfg) / "2026-12-19.md").mkdir(parents=True)  # stands in for a file another program holds open
    with pytest.raises(OSError, match="2026-12-19.md"):
        render(con, diary_dir(cfg), TZ)
    con.close()
    assert "## proj: T" in _text(cfg, "2026-12-20")
