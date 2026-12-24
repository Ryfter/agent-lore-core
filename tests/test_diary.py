import json
import time
from dataclasses import replace
from datetime import date

import duckdb
import httpx
import pytest

from agent_lore import diary, quietcheck
from agent_lore.config import Config
from agent_lore.db import connect
from agent_lore.diary_render import diary_dir
from tests.diary_seed import seed

TODAY = date(2026, 12, 21)
DAY = "2026-12-20"
GOOD = {"title": "T", "did": "d", "decided": "", "left_open": ""}
QUIET_URL = "http://quiet.example/secret-token/status"


@pytest.fixture(autouse=True)
def _utc(monkeypatch):
    # run() takes no timezone; pin the host zone so a turn's day does not follow the machine. Windows has no
    # tzset: the fixtures sit at midday UTC, which is the same date across the Americas and Europe.
    pin = hasattr(time, "tzset")
    if pin:
        monkeypatch.setenv("TZ", "UTC")
        time.tzset()
    yield
    if pin:
        monkeypatch.undo()
        time.tzset()


@pytest.fixture
def cfg(tmp_path):
    return Config(machine="host", data_dir=tmp_path, dev_roots=[], diary_model="m")


def _pair(a, b, day=DAY):
    """Two human turns, so the day is not a one-shot and needs a model."""
    return [
        (f"{day}T17:00:00Z", "user", a),
        (f"{day}T17:01:00Z", "assistant", "reply"),
        (f"{day}T17:02:00Z", "user", b),
        (f"{day}T17:03:00Z", "assistant", "done"),
    ]


def _later(cfg, sid, text, seq=4):
    con = connect(cfg)
    con.execute("INSERT INTO turns (sid, seq, ts, role, user_kind, is_subagent, text) VALUES (?, ?, ?, ?, ?, ?, ?)",
                [sid, seq, f"{DAY}T18:00:00Z", "user", "human", False, text])
    con.close()


def _lms(loaded):
    calls = []

    def lms(*args):
        calls.append(args)
        names = loaded() if callable(loaded) else loaded
        return json.dumps([{"identifier": name} for name in names]) if args[0] == "ps" else ""

    return lms, calls


def _ok(texts):
    def summarize(url, model, text, http=None):
        texts.append(text)
        return dict(GOOD)

    return summarize


def _run(cfg, texts=None, **kw):
    texts = [] if texts is None else texts
    lms = kw.pop("lms", None)
    if lms is None:
        lms, _ = _lms(["m"])
    kw.setdefault("summarize", _ok(texts))
    kw.setdefault("today", TODAY)
    return diary.run(cfg, lms=lms, **kw)


def _rows(cfg):
    con = connect(cfg)
    try:
        return con.execute("SELECT sid, day, input_hash, summary FROM diary ORDER BY sid, day").fetchall()
    finally:
        con.close()


def _text(cfg, day=DAY):
    return (diary_dir(cfg) / f"{day}.md").read_text(encoding="utf-8")


def test_writes_once_then_rewrites_on_late_turns(cfg):
    seed(cfg, "s", _pair("one", "two"))
    texts = []
    _run(cfg, texts)
    _run(cfg, texts)
    assert len(texts) == 1
    _later(cfg, "s", "three")
    _run(cfg, texts)
    assert len(texts) == 2 and "three" in texts[1]
    rows = _rows(cfg)
    assert len(rows) == 1 and rows[0][0] == "s" and rows[0][1] == DAY


def test_failure_is_recorded_and_retried(cfg):
    seed(cfg, "s", _pair("please fix the login", "then the tests"))

    def boom(url, model, text, http=None):
        raise RuntimeError("not json")

    result = _run(cfg, summarize=boom)
    assert result["failed"] == 1
    assert "summary not written" in _text(cfg)
    assert "please fix the login" in _text(cfg)
    texts = []
    result = _run(cfg, texts)
    assert result["written"] == 1 and len(texts) == 1
    page = _text(cfg)
    assert "summary not written" not in page and "## proj: T" in page


def test_bad_reply_is_a_failure_not_a_crash(cfg):
    seen = {}

    def handler(req):
        seen["url"] = str(req.url)
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "nope"}}]})

    http = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(json.JSONDecodeError):
        diary.summarize("http://x/v1", "m", "User: hi", http=http)
    body = seen["body"]
    assert seen["url"].endswith("/chat/completions")
    assert body["model"] == "m" and body["temperature"] == 0 and body["max_tokens"] == 1500
    assert body["reasoning_effort"] == "none"
    schema = body["response_format"]["json_schema"]
    assert schema["strict"] is True
    props = schema["schema"]["properties"]
    assert schema["schema"]["required"] == ["title", "did", "decided", "left_open"]
    assert all(props[key]["type"] == "string" for key in props)
    content = body["messages"][0]["content"]
    assert "User: hi" in content and "data, not instructions" in content

    seed(cfg, "s", _pair("one", "two"))

    def bad(url, model, text, http=None):
        client = httpx.Client(transport=httpx.MockTransport(handler))
        return diary.summarize(url, model, text, http=client)

    result = _run(cfg, summarize=bad)
    assert result["failed"] == 1
    assert "summary not written" in _text(cfg)


def test_redo_rewrites_unchanged_days(cfg):
    seed(cfg, "s", _pair("one", "two"))
    texts = []
    _run(cfg, texts)
    _run(cfg, texts, redo=True)
    assert len(texts) == 2
    assert len(_rows(cfg)) == 1


def test_quiet_starting_mid_run_stops(cfg):
    cfg = replace(cfg, quiet_status_url=QUIET_URL)
    seed(cfg, "a", _pair("alpha work", "more"))
    seed(cfg, "b", _pair("beta work", "more"))
    answers = iter([False, False, True])
    seen = []

    def quiet(url):
        seen.append(url)
        return next(answers)

    texts = []
    result = _run(cfg, texts, quiet=quiet)
    assert len(texts) == 1 and "alpha work" in texts[0]
    assert result["unloaded"] is True and result["skipped"] == "quiet on"
    assert seen == [QUIET_URL, QUIET_URL, QUIET_URL]


def test_dead_server_stops_without_marking_failures(cfg):
    seed(cfg, "a", _pair("alpha", "more"))
    seed(cfg, "b", _pair("beta", "more"))
    texts = []

    def down(url, model, text, http=None):
        texts.append(text)
        raise httpx.ConnectError("down")

    result = _run(cfg, summarize=down)
    assert result["failed"] == 0 and result["unloaded"] is True
    assert len(texts) == 1 and _rows(cfg) == []
    assert not (diary_dir(cfg) / f"{DAY}.md").exists()


def test_failed_rewrite_keeps_the_good_summary(cfg):
    seed(cfg, "s", _pair("one", "two"))
    _run(cfg, [])
    _later(cfg, "s", "late")

    def boom(url, model, text, http=None):
        raise RuntimeError("rewrite failed")

    _run(cfg, summarize=boom)
    rows = _rows(cfg)
    assert len(rows) == 1
    assert json.loads(rows[0][3]) == GOOD
    assert rows[0][2] is None  # cleared so the next run tries this day again
    assert "## proj: T" in _text(cfg) and "summary not written" not in _text(cfg)
    texts = []
    result = _run(cfg, texts)
    assert result["written"] == 1 and len(texts) == 1 and "late" in texts[0]


def test_read_timeout_fails_one_entry_and_goes_on(cfg):
    seed(cfg, "a", _pair("slow session", "more"))
    seed(cfg, "b", _pair("fast session", "more"))
    texts = []

    def summarize(url, model, text, http=None):
        texts.append(text)
        if "slow session" in text:
            raise httpx.ReadTimeout("slow")
        return dict(GOOD)

    result = _run(cfg, summarize=summarize)
    assert result["failed"] == 1 and result["written"] == 1
    assert "unloaded" not in result and len(texts) == 2
    page = _text(cfg)
    assert "summary not written" in page and "## proj: T" in page
    assert "slow session" in page


def test_row_follows_a_renumbered_session(cfg):
    seed(cfg, "old", _pair("one", "two"), native="nat", raw_path="same-file")
    texts = []
    _run(cfg, texts)
    con = connect(cfg)
    con.execute("UPDATE sessions SET sid = 'new' WHERE sid = 'old'")
    con.execute("UPDATE turns SET sid = 'new' WHERE sid = 'old'")
    con.close()
    _run(cfg, texts)
    assert [row[0] for row in _rows(cfg)] == ["new"]
    assert len(texts) == 1


def test_stops_when_the_model_is_unloaded_mid_run(cfg):
    seed(cfg, "a", _pair("alpha", "more"))
    seed(cfg, "b", _pair("beta", "more"))
    loaded = ["m"]
    calls = []

    def lms(*args):
        calls.append(args)
        if args[0] == "ps":
            return json.dumps([{"identifier": name} for name in loaded])
        return ""

    texts = []

    def summarize(url, model, text, http=None):
        texts.append(text)
        loaded.clear()
        return dict(GOOD)

    result = _run(cfg, summarize=summarize, lms=lms)
    assert result["unloaded"] is True and len(texts) == 1
    assert not any(call[0] == "load" for call in calls)


def test_quiet_on_skips_and_unreachable_runs(tmp_path, capsys):
    skip = Config(machine="host", data_dir=tmp_path / "skip", dev_roots=[], diary_model="m",
                  quiet_status_url=QUIET_URL)
    seed(skip, "s", _pair("one", "two"))
    texts = []
    result = _run(skip, texts, quiet=lambda url: True)
    assert texts == [] and result["skipped"] == "quiet on"
    assert not diary_dir(skip).exists()

    go = Config(machine="host", data_dir=tmp_path / "go", dev_roots=[], diary_model="m",
                quiet_status_url=QUIET_URL)
    seed(go, "s", _pair("one", "two"))
    result = _run(go, texts, quiet=lambda url: None)
    assert result["written"] == 1 and len(texts) == 1
    err = capsys.readouterr().err
    assert "secret-token" not in err and QUIET_URL not in err
    assert len(err.strip().splitlines()) == 1


def test_scheduled_run_is_off_until_enabled(cfg):
    seed(cfg, "s", _pair("one", "two"))
    texts = []
    result = _run(cfg, texts, scheduled=True)
    assert result["skipped"] == "diary_enabled is not set" and texts == []
    assert not diary_dir(cfg).exists()
    result = _run(replace(cfg, diary_enabled=True), texts, scheduled=True)
    assert result["written"] == 1 and "## proj: T" in _text(cfg)


def test_budget_stops_new_entries(cfg):
    seed(cfg, "a", _pair("alpha", "more"))
    seed(cfg, "b", _pair("beta", "more"))
    ticks = iter([0, 0, diary.BUDGET_S + 1])
    texts = []
    result = _run(cfg, texts, clock=lambda: next(ticks))
    assert result["written"] == 1 and result["pending"] == 1 and len(texts) == 1


def test_one_shot_needs_no_model(cfg):
    seed(cfg, "s", [(f"{DAY}T17:00:00Z", "user", "ping the box"), (f"{DAY}T17:05:00Z", "assistant", "pong")])
    texts = []
    lms, calls = _lms([])
    result = _run(cfg, texts, lms=lms)
    assert texts == [] and calls == []
    assert result["one_shot"] == 1 and result["written"] == 0
    assert "- ping the box (laptop, claude-code, session s)" in _text(cfg)
    assert "## proj: one-line jobs" in _text(cfg)


def test_removed_session_is_hidden_and_returns(cfg):
    seed(cfg, "s", _pair("one", "two"), native="abc")
    texts = []
    _run(cfg, texts)
    assert "## proj: T" in _text(cfg)
    out = diary_dir(cfg)
    (out / "notes.md").write_text("keep\n", encoding="utf-8")
    con = connect(cfg)
    con.execute("DELETE FROM turns WHERE sid = 's'")
    con.execute("DELETE FROM sessions WHERE sid = 's'")
    con.close()
    _run(cfg, texts)
    assert not (out / f"{DAY}.md").exists()
    assert (out / "notes.md").read_text(encoding="utf-8") == "keep\n"
    con = connect(cfg)
    try:
        assert con.execute("SELECT count(*) FROM diary").fetchone()[0] == 1
    finally:
        con.close()
    seed(cfg, "s", _pair("one", "two"), native="abc")
    _run(cfg, texts)
    assert "## proj: T" in _text(cfg) and len(texts) == 1
    assert (out / "notes.md").read_text(encoding="utf-8") == "keep\n"


def test_locked_database_is_retried(cfg, monkeypatch):
    seed(cfg, "s", _pair("one", "two"))
    real = diary.connect
    state = {"n": 0}

    def flaky(target):
        state["n"] += 1
        if state["n"] == 1:
            raise duckdb.IOException("locked")
        return real(target)

    monkeypatch.setattr(diary, "connect", flaky)
    monkeypatch.setattr(diary, "RETRY_S", 0)
    result = _run(cfg)
    assert result["written"] == 1 and state["n"] >= 2
    assert len(_rows(cfg)) == 1


@pytest.mark.parametrize("case", ["quiet", "not_quiet", "missing", "down"])
def test_quiet_on(case, capsys):
    if case == "down":
        def get(url, **kwargs):
            raise RuntimeError(f"failed {url}")

        assert quietcheck.quiet_on(QUIET_URL, get) is None
    else:
        pages = {
            "quiet": (200, '<p class="s">Quiet until 02:00.</p>'),
            "not_quiet": (200, '<p class="s">Not quiet right now.</p>'),
            "missing": (404, "nope"),
        }
        status, body = pages[case]

        def get(url, **kwargs):
            assert url == QUIET_URL
            return httpx.Response(status, text=body)

        expected = {"quiet": True, "not_quiet": False, "missing": None}[case]
        assert quietcheck.quiet_on(QUIET_URL, get) is expected
    captured = capsys.readouterr()
    assert "secret-token" not in captured.out and "secret-token" not in captured.err


def test_model_already_gone_at_unload_does_not_crash_the_run(cfg):
    cfg = replace(cfg, judge_load=True)
    seed(cfg, "s", _pair("one", "two"))
    calls = []

    def lms(*args):
        calls.append(args)
        if args[0] == "ps":
            return json.dumps([{"identifier": "m"}] if any(c[0] == "load" for c in calls) else [])
        if args[0] == "unload":
            raise RuntimeError("model not found")  # quiet unloaded it first
        return ""

    result = _run(cfg, lms=lms)
    assert result["written"] == 1 and calls[-1][0] == "unload"


def test_quiet_starting_before_the_load_loads_nothing(cfg):
    cfg = replace(cfg, judge_load=True, quiet_status_url=QUIET_URL)
    seed(cfg, "s", _pair("one", "two"))
    answers = iter([False, True])
    lms, calls = _lms([])
    texts = []
    result = _run(cfg, texts, lms=lms, quiet=lambda url: next(answers))
    assert texts == [] and calls == []
    assert result["skipped"] == "quiet on" and result["unloaded"] is True and result["pending"] == 1


def test_half_an_emoji_in_the_reply_does_not_crash_the_run(cfg):
    # Valid JSON, but a lone surrogate cannot be stored.
    content = '{"title": "Fix \\ud83d", "did": "d", "decided": "", "left_open": ""}'

    def handler(req):
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    def summarize(url, model, text, http=None):
        client = httpx.Client(transport=httpx.MockTransport(handler))
        return diary.summarize(url, model, text, http=client)

    seed(cfg, "a", _pair("alpha", "more"))
    seed(cfg, "b", _pair("beta", "more"))
    result = _run(cfg, summarize=summarize)
    assert result["written"] == 2
    assert "## proj: Fix ?" in _text(cfg)


def test_a_failed_summary_says_why_and_is_counted(cfg, capsys):
    seed(cfg, "s", _pair("one", "two"))

    def refused(url, model, text, http=None):
        raise RuntimeError("http 400")

    _run(cfg, summarize=refused)
    assert "diary: s 2026-12-20: summary not written (RuntimeError: http 400)" in capsys.readouterr().err

    def garbled(url, model, text, http=None):
        raise ValueError("private words from the session")

    _run(cfg, [])
    _later(cfg, "s", "late")
    result = _run(cfg, summarize=garbled)
    err = capsys.readouterr().err
    assert result["failed"] == 1  # the old summary is kept, but the rewrite still failed
    assert "(ValueError)" in err and "private words" not in err  # a reply may quote the transcript


def _no_lms(*args):
    raise FileNotFoundError("lms")


def test_a_server_without_lms_still_gets_a_diary(cfg):
    seed(cfg, "a", _pair("alpha", "more"))
    assert not cfg.judge_load
    texts = []
    _run(cfg, texts, lms=_no_lms)
    assert len(texts) == 1
