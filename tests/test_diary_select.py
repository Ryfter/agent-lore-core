import time
from datetime import date, timedelta, timezone

import pytest

from agent_lore.config import Config
from agent_lore.db import connect
from agent_lore.diary_select import gather, local_day
from tests.diary_seed import seed

TZ = timezone(timedelta(hours=-7))
SINCE = date(2026, 12, 7)
TODAY = date(2026, 12, 21)


@pytest.fixture
def cfg(tmp_path):
    return Config(machine="host", data_dir=tmp_path, dev_roots=[])


def _gather(cfg):
    con = connect(cfg)
    try:
        return gather(con, SINCE, TODAY, TZ)
    finally:
        con.close()


def test_selection_keeps_last_reply_before_each_prompt_and_of_the_day(cfg):
    seed(cfg, "s", [("2026-12-20T17:00:00Z", "user", "one"), ("2026-12-20T17:01:00Z", "assistant", "thinking"),
                    ("2026-12-20T17:02:00Z", "assistant", "done one"), ("2026-12-20T17:03:00Z", "user", "<system-reminder>"),
                    ("2026-12-20T17:04:00Z", "assistant", "sub", True), ("2026-12-20T17:05:00Z", "user", "two"),
                    ("2026-12-20T17:06:00Z", "assistant", "done two")])
    [e] = _gather(cfg)
    assert e.text == "User: one\n\nAgent: done one\n\nUser: two\n\nAgent: done two"
    assert e.one_shot is None and e.fallback == "one"
    assert e.first_at == "2026-12-20T17:00:00Z" and e.last_at == "2026-12-20T17:06:00Z"


def test_day_boundary_is_local_and_work_after_midnight_is_kept(cfg):
    seed(cfg, "s", [("2026-12-20T06:00:00Z", "user", "a"), ("2026-12-20T06:30:00Z", "user", "b"),
                    ("2026-12-20T08:00:00Z", "assistant", "finished")])
    assert [(e.day, e.text) for e in _gather(cfg)] == [("2026-12-20", "Agent: finished"), ("2026-12-19", "User: a\n\nUser: b")]


def test_one_shot_missing_time_today_and_old_days(cfg):
    seed(cfg, "one", [(None, "user", "x" * 300), (None, "assistant", "ok")], started="2026-12-20T17:00:00Z")
    seed(cfg, "none", [(None, "user", "lost")])
    seed(cfg, "old", [("2026-12-01T17:00:00Z", "user", "old")])
    seed(cfg, "today", [("2026-12-21T17:00:00Z", "user", "today")])
    seed(cfg, "agentonly", [("2026-12-20T17:00:00Z", "assistant", "hi")])
    [e] = _gather(cfg)
    assert e.sid == "one" and e.one_shot == "x" * 100
    assert e.day == "2026-12-20" and e.fallback == "x" * 200
    assert e.text == "User: " + ("x" * 300) + "\n\nAgent: ok"
    assert e.first_at == "2026-12-20T17:00:00Z" and e.last_at == "2026-12-20T17:00:00Z"


def test_one_shot_reply_the_next_day_stays_on_the_prompt(cfg):
    seed(cfg, "s", [("2026-12-20T06:00:00Z", "user", "only prompt"),
                    ("2026-12-20T08:00:00Z", "assistant", "next day reply")])
    [e] = _gather(cfg)
    assert e.day == "2026-12-19" and e.one_shot == "only prompt"
    assert e.text == "User: only prompt"


def test_later_prompt_changes_the_first_days_hash(cfg):
    seed(cfg, "s", [("2026-12-19T18:00:00Z", "user", "first")])
    [before] = _gather(cfg)
    assert before.day == "2026-12-19" and before.one_shot == "first"
    con = connect(cfg)
    con.execute("INSERT INTO turns (sid, seq, ts, role, user_kind, is_subagent, text) VALUES (?, ?, ?, ?, ?, ?, ?)",
                ["s", 1, "2026-12-20T18:00:00Z", "user", "human", False, "second"])
    con.close()
    days = {e.day: e for e in _gather(cfg)}
    assert days["2026-12-19"].one_shot is None
    assert days["2026-12-19"].text == before.text
    assert days["2026-12-19"].input_hash != before.input_hash
    assert days["2026-12-20"].text == "User: second"


def test_long_day_is_capped_at_both_ends_and_naive_time_is_utc(cfg):
    seed(cfg, "s", [("2026-12-20T17:00:00", "user", "A" * 30_000), ("2026-12-20T17:01:00", "user", "Z" * 30_000)])
    [e] = _gather(cfg)
    assert len(e.text) <= 40_010 and e.text.startswith("User: A") and e.text.endswith("Z")
    # 6 chars of "User: " plus the first 14,994 A's, then the last 25,000 Z's. The middle is dropped.
    assert e.text == ("User: " + "A" * 14_994) + ("Z" * 25_000)
    assert e.fallback == "A" * 200 and e.one_shot is None
    assert e.day == "2026-12-20"
    assert local_day("2026-12-20T06:30:00", TZ) == "2026-12-19"
    assert local_day("2026-12-20T06:30:00Z", TZ) == "2026-12-19"


@pytest.mark.skipif(not hasattr(time, "tzset"), reason="needs tzset to pin the local zone")
def test_local_day_uses_the_offset_of_that_date_not_todays(monkeypatch):
    monkeypatch.setenv("TZ", "America/Denver")
    time.tzset()
    try:  # 06:30 UTC is 23:30 the day before in January (-7) and 00:30 the same day in July (-6)
        assert local_day("2026-01-15T06:30:00Z") == "2026-01-14"
        assert local_day("2026-07-15T06:30:00Z") == "2026-07-15"
    finally:
        monkeypatch.undo()
        time.tzset()


def test_unreadable_timestamp_is_left_out_not_a_crash(cfg):
    seed(cfg, "s", [("garbage", "user", "bad time"), ("2026-12-20T17:00:00Z", "user", "good")])
    [e] = _gather(cfg)
    assert e.text == "User: good"
