import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import duckdb
import pytest

from agent_lore import search
from agent_lore.config import Config
from agent_lore.db import connect, db_path
from agent_lore.diary_render import diary_dir
from tests.diary_seed import seed


def _zone(monkeypatch, name):
    if not hasattr(time, "tzset"):
        return False
    monkeypatch.setenv("TZ", name)
    time.tzset()
    return True


@pytest.fixture(autouse=True)
def _utc(monkeypatch):
    pinned = _zone(monkeypatch, "UTC")
    yield
    if pinned:
        monkeypatch.undo()
        time.tzset()


@pytest.fixture
def cfg(tmp_path):
    return Config(machine="host", data_dir=tmp_path, dev_roots=[])


def _ids(cfg, words, **kwargs):
    return [hit["native_id"] for hit in search.find(cfg, words, **kwargs)]


def _diary(cfg, sid, summary, day="2026-12-20", last_at=None):
    con = connect(cfg)
    con.execute(
        "INSERT INTO diary (sid, day, agent, machine, native_id, raw_path, input_hash, model, summary, last_at) "
        "VALUES (?, ?, 'claude_code', 'laptop', ?, ?, 'h', 'm', ?, ?)",
        [sid, day, sid, sid, summary, last_at])
    con.close()


def test_every_word_must_appear_anywhere_in_the_session(cfg):
    with pytest.raises(SystemExit):
        search.find(cfg, "alpha")
    assert not search.index_path(cfg).exists()
    seed(cfg, "both", [("2026-12-20T17:00:00Z", "user", "see alpha here"),
                       ("2026-12-20T17:05:00Z", "assistant", "then beta later")])
    seed(cfg, "only", [("2026-12-20T18:00:00Z", "user", "only ALPHA")])
    seed(cfg, "percent", [("2026-12-20T19:00:00Z", "user", "keep 100% of it"),
                          ("2026-12-20T19:01:00Z", "assistant", "done")])
    seed(cfg, "percent_no", [("2026-12-20T19:02:00Z", "user", "keep 1000 of it"),
                             ("2026-12-20T19:03:00Z", "assistant", "done")])
    seed(cfg, "under", [("2026-12-20T19:04:00Z", "user", "save_all the files"),
                        ("2026-12-20T19:05:00Z", "assistant", "done")])
    seed(cfg, "under_no", [("2026-12-20T19:06:00Z", "user", "saveXall the files"),
                           ("2026-12-20T19:07:00Z", "assistant", "done")])
    assert search.build_index(cfg) == {"sessions": 6, "rows": 11}
    assert _ids(cfg, "alpha beta") == ["both"]
    assert _ids(cfg, "alpha missing") == []
    assert _ids(cfg, "ALPHA") == ["only", "both"]
    assert _ids(cfg, "100%") == ["percent"]
    assert _ids(cfg, "save_all") == ["under"]
    assert search.format_results([]) == "no match"


def test_subagent_and_injected_text_is_not_searched(cfg):
    seed(cfg, "s", [("2026-12-20T17:00:00Z", "user", "visible human prompt"),
                    ("2026-12-20T17:01:00Z", "assistant", "visible reply"),
                    ("2026-12-20T17:02:00Z", "assistant", "subagent-only-token", True),
                    ("2026-12-20T17:03:00Z", "user", "<injected-only-token>")])
    con = connect(cfg)
    con.execute("INSERT INTO turns (sid, seq, ts, role, user_kind, is_subagent, text) VALUES (?, ?, ?, ?, ?, ?, ?)",
                ["s", 4, "2026-12-20T17:04:00Z", "user", "agent", False, "agent-sent-only-token"])
    con.close()
    seed(cfg, "ghost", [("2026-12-20T17:00:00Z", "assistant", "ghost-subagent-token", True),
                        ("2026-12-20T17:01:00Z", "user", "<ghost-injected>")])
    assert search.build_index(cfg) == {"sessions": 1, "rows": 2}
    assert _ids(cfg, "visible") == ["s"]
    assert _ids(cfg, "subagent-only-token") == []
    assert _ids(cfg, "injected-only-token") == []
    assert _ids(cfg, "agent-sent-only-token") == []
    assert _ids(cfg, "ghost-subagent-token") == []


def test_diary_summary_is_searched(cfg):
    seed(cfg, "s", [("2026-12-20T17:00:00Z", "user", "ordinary prompt"),
                    ("2026-12-20T17:01:00Z", "assistant", "ordinary reply")])
    _diary(cfg, "s", json.dumps({"title": "Fix login", "did": "patched the zephyr coil", "decided": "", "left_open": ""}),
           last_at="2026-12-20T17:01:00Z")
    seed(cfg, "sumonly", [("2026-12-20T12:00:00Z", "user", "<not this>")])
    _diary(cfg, "sumonly", json.dumps({"one_shot": "deploy the widgetron"}))
    seed(cfg, "bad", [("2026-12-18T17:00:00Z", "user", "hello there")])
    _diary(cfg, "bad", json.dumps({"failed": "could not write the xylophone note"}))
    assert search.build_index(cfg) == {"sessions": 3, "rows": 6}
    assert _ids(cfg, "zephyr") == ["s"]
    assert "zephyr" in search.find(cfg, "zephyr")[0]["line"]
    assert "ordinary" not in search.find(cfg, "zephyr")[0]["line"]
    assert _ids(cfg, "widgetron") == ["sumonly"]
    assert _ids(cfg, "xylophone") == ["bad"]
    assert _ids(cfg, "title") == []
    assert _ids(cfg, "ordinary") == ["s"]


def test_multi_turn_before_one_shot_each_newest_first(cfg):
    seed(cfg, "multi-old", [("2026-12-10T15:00:00Z", "user", "shared one"),
                            ("2026-12-10T16:00:00Z", "user", "shared two")], native="multi-old")
    seed(cfg, "multi-new", [("2026-12-18T15:00:00Z", "user", "shared one"),
                            ("2026-12-18T16:00:00Z", "assistant", "shared reply"),
                            ("2026-12-18T17:00:00Z", "user", "shared two")], native="multi-new")
    seed(cfg, "shot-new", [("2026-12-20T15:00:00Z", "user", "shared once"),
                           ("2026-12-20T16:00:00Z", "assistant", "shared done")], native="shot-new")
    seed(cfg, "shot-old", [("2026-12-12T15:00:00Z", "user", "shared once")], native="shot-old")
    search.build_index(cfg)
    assert _ids(cfg, "shared") == ["multi-new", "multi-old", "shot-new", "shot-old"]


def test_since_project_and_limit(cfg):
    seed(cfg, "a", [("2026-12-18T17:00:00Z", "user", "needle work"),
                    ("2026-12-18T17:01:00Z", "user", "more")], project="alpha-app", native="a")
    seed(cfg, "b", [("2026-12-20T17:00:00Z", "user", "needle work"),
                    ("2026-12-20T17:01:00Z", "user", "more")], project="beta-app", native="b")
    seed(cfg, "c", [("2026-12-19T17:00:00Z", "user", "needle work"),
                    ("2026-12-19T17:01:00Z", "user", "more")], project="alphabet", native="c")
    seed(cfg, "d", [("2026-12-20T18:00:00Z", "user", "other work"),
                    ("2026-12-20T18:01:00Z", "user", "more")], project="alpha-app", native="d")
    search.build_index(cfg)
    assert _ids(cfg, "needle") == ["b", "c", "a"]
    assert [hit["last_day"] for hit in search.find(cfg, "needle")] == ["2026-12-20", "2026-12-19", "2026-12-18"]
    assert _ids(cfg, "needle", since="2026-12-19") == ["b", "c"]
    assert _ids(cfg, "needle", since="2026-12-20") == ["b"]
    assert _ids(cfg, "needle", since="2026-12-21") == []
    assert _ids(cfg, "needle", project="alpha") == ["c", "a"]
    assert _ids(cfg, "needle", project="ALPHA") == ["c", "a"]
    assert _ids(cfg, "needle", project="a_p") == []
    assert _ids(cfg, "needle", since="2026-12-19", project="alpha") == ["c"]
    assert _ids(cfg, "needle", limit=1) == ["b"]


def test_result_line_and_reopen(cfg):
    token = "ghp_" + ("a" * 36)
    seed(cfg, "s", [("2026-12-20T17:00:00Z", "user", "unrelated"),
                    ("2026-12-20T17:30:00Z", "assistant", "before\nplease Fix the login " + token + " after")],
         agent="claude_code", machine="laptop", project="proj", native="abc")
    search.build_index(cfg)
    [hit] = search.find(cfg, "fix")
    assert set(hit) == {"last_day", "machine", "agent", "project", "native_id", "line", "reopen"}
    assert hit["last_day"] == "2026-12-20"
    assert (hit["machine"], hit["agent"], hit["project"], hit["native_id"]) == ("laptop", "claude_code", "proj", "abc")
    assert "before please" in hit["line"]
    assert "Fix" in hit["line"] and "after" in hit["line"]
    assert "\n" not in hit["line"] and "unrelated" not in hit["line"]
    assert token not in hit["line"] and "[REDACTED]" in hit["line"]
    assert hit["reopen"] == "Reopen (on laptop, in /w/proj): claude --resume abc"
    formatted = search.format_results([hit])
    assert hit["line"] in formatted and hit["reopen"] in formatted and token not in formatted


def test_show_merges_two_copies_of_one_native_id(cfg):
    seed(cfg, "s1", [("2026-12-20T18:00:00Z", "user", "later from archive-host"),
                     ("2026-12-20T18:01:00Z", "assistant", "subagent secret", True)],
         machine="archive-host", native="abc")
    seed(cfg, "s2", [("2026-12-20T16:00:00Z", "assistant", "early from laptop"),
                     ("2026-12-20T16:00:00Z", "user", "second at the same time"),
                     ("2026-12-20T16:30:00Z", "user", "<injected aside>")],
         machine="laptop", native="abc")
    con = connect(cfg)
    con.execute("INSERT INTO turns (sid, seq, ts, role, user_kind, is_subagent, text) VALUES (?, ?, ?, ?, ?, ?, ?)",
                ["s2", 3, "2026-12-20T16:45:00Z", "user", "agent", False, "agent sent secret"])
    con.close()
    seed(cfg, "other", [("2026-12-20T15:00:00Z", "user", "someone else")], native="zzz")
    search.build_index(cfg)
    text = search.show(cfg, "abc")
    assert text.index("early from laptop") < text.index("second at the same time") < text.index("later from archive-host")
    assert "subagent secret" not in text and "injected aside" not in text and "agent sent secret" not in text
    assert "someone else" not in text
    with pytest.raises(SystemExit):
        search.show(cfg, "ab")
    with pytest.raises(SystemExit):
        search.show(cfg, "no-such")


def test_day_refuses_anything_but_a_date(cfg, monkeypatch):
    reads = []
    real_read = Path.read_text

    def spy(self, *args, **kwargs):
        reads.append(self)
        return real_read(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", spy)
    with pytest.raises(SystemExit):
        search.read_day(cfg, "../../x")
    with pytest.raises(SystemExit):
        search.read_day(cfg, "2026-12-20/..")
    assert reads == []
    folder = diary_dir(cfg)
    folder.mkdir(parents=True)
    (folder / "2026-12-20.md").write_text("day body é\n", encoding="utf-8")
    assert search.read_day(cfg, "2026-12-20") == "day body é\n"
    assert reads
    with pytest.raises(SystemExit):
        search.read_day(cfg, "2026-12-21")


def test_find_works_while_the_database_is_locked(cfg):
    seed(cfg, "s", [("2026-12-20T17:00:00Z", "user", "locked-word alpha"),
                    ("2026-12-20T17:05:00Z", "user", "beta")])
    search.build_index(cfg)
    # Same-process DuckDB connections do not conflict. Hold the file from another process.
    holder = subprocess.Popen(
        [sys.executable, "-c",
         "import sys, duckdb\n"
         f"con = duckdb.connect({str(db_path(cfg))!r})\n"
         "con.execute('select 1')\n"
         "print('held', flush=True)\n"
         "sys.stdin.read()\n"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        with pytest.raises(duckdb.IOException):
            duckdb.connect(str(db_path(cfg)))
        assert _ids(cfg, "locked-word") == ["s"]
    finally:
        holder.stdin.close()
        holder.wait(timeout=5)


def test_swap_is_retried_and_old_index_survives(cfg, monkeypatch):
    seed(cfg, "old", [("2026-12-20T17:00:00Z", "user", "kept word"),
                      ("2026-12-20T17:01:00Z", "user", "more")])
    assert search.build_index(cfg)["sessions"] == 1
    seed(cfg, "new", [("2026-12-20T18:00:00Z", "user", "fresh word"),
                      ("2026-12-20T18:01:00Z", "user", "more")])
    calls = {"n": 0}
    real = os.replace

    def boom(src, dst):
        calls["n"] += 1
        raise PermissionError("busy")

    monkeypatch.setattr(search.os, "replace", boom)
    monkeypatch.setattr(search, "SWAP_RETRY_S", 0)
    with pytest.raises(PermissionError):
        search.build_index(cfg)
    assert calls["n"] == 5
    assert _ids(cfg, "kept") == ["old"]
    assert _ids(cfg, "fresh") == []

    tmp = search.index_path(cfg).with_name("search.sqlite.tmp")
    tmp.write_text("garbage", encoding="utf-8")
    calls["n"] = 0

    def once(src, dst):
        calls["n"] += 1
        if calls["n"] == 1:
            raise PermissionError("busy")
        return real(src, dst)

    monkeypatch.setattr(search.os, "replace", once)
    search.build_index(cfg)
    assert calls["n"] == 2
    assert _ids(cfg, "fresh") == ["new"]
    assert _ids(cfg, "kept") == ["old"]


def test_last_day_is_the_local_day_the_diary_uses(cfg, monkeypatch):
    if not _zone(monkeypatch, "America/Denver"):
        pytest.skip("needs tzset to pin the local zone")
    seed(cfg, "s", [("2026-12-21T05:00:00Z", "user", "late evening work")])
    search.build_index(cfg)
    assert [hit["last_day"] for hit in search.find(cfg, "evening")] == ["2026-12-20"]


def test_looking_up_one_session_does_not_scan_the_whole_index(cfg):
    seed(cfg, "s", [("2026-12-20T17:00:00Z", "user", "word")])
    search.build_index(cfg)
    con = sqlite3.connect(search.index_path(cfg))
    plan = con.execute("EXPLAIN QUERY PLAN SELECT 1 FROM chunks WHERE sid = ? AND instr(folded, ?) > 0",
                       ["s", "word"]).fetchall()
    con.close()
    assert "USING INDEX" in str(plan)


def test_agent_dispatched_sessions_rank_after_multi_turn_ones(cfg):
    seed(cfg, "mine", [("2026-12-10T15:00:00Z", "user", "shared one"), ("2026-12-10T16:00:00Z", "user", "shared two")])
    seed(cfg, "job", [("2026-12-20T15:00:00Z", "user", "<dispatched>"),
                      ("2026-12-20T15:05:00Z", "assistant", "shared job done")])
    search.build_index(cfg)
    assert _ids(cfg, "shared") == ["mine", "job"]
