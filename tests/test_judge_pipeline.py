from datetime import datetime, timedelta, timezone

import pytest

from agent_lore import report
from agent_lore.config import Config
from agent_lore.db import connect
from agent_lore.judge import pipeline
from agent_lore.judge.base import JudgeResult


class FakeJudge:
    def __init__(self, url, script):
        self.name = "fake"
        self.url = url
        self.script = script  # url -> list of results to return in order
        self.windows: list[str] = []

    def ask(self, window, questions):
        self.windows.append(window)
        queue = self.script[self.url]
        return queue.pop(0) if queue else _ok(0.9)


def _ok(p, category="loop"):
    return JudgeResult({"real_problem": p, "category": category, "cost": 2, "root_cause": "x"}, True, None, 0.1, "m")


def _down():
    return JudgeResult({}, False, "ConnectError: refused", 0.0, "m")


def _cfg(tmp_path, **kw):
    return Config(machine="archive-host", data_dir=tmp_path, dev_roots=[], **kw)


def _seed(cfg, n=3, same_window=False):
    con = connect(cfg)
    con.execute("INSERT INTO sessions (sid, agent, machine, n_turns) VALUES ('s', 'claude_code', 'archive-host', 20)")
    for seq in range(20):
        con.execute("INSERT INTO turns (sid, seq, role, text) VALUES ('s', ?, 'assistant', ?)", [seq, f"step {seq}"])
    base = datetime(2026, 10, 12, tzinfo=timezone.utc)
    for i in range(n):
        turn = 5 if same_window else 2 + i * 6
        con.execute("INSERT INTO flags (flag_id, rule, sid, turn_from, turn_to, severity, evidence, created_at) "
                    "VALUES (?, 'tool_error', 's', ?, ?, 2, '{}', ?)", [f"f{i}", turn, turn, base + timedelta(minutes=i)])
    con.close()


def _make(script, made):
    def make(url, spec):
        judge = FakeJudge(url, script)
        made.append(judge)
        return judge
    return make


def _incidents(cfg):
    con = connect(cfg)
    pipeline.ensure_schema(con)
    rows = con.execute("SELECT flag_id, endpoint, confirmed_p FROM incidents ORDER BY flag_id").fetchall()
    con.close()
    return rows


def test_off_without_a_judge_model(tmp_path):
    cfg = _cfg(tmp_path)
    _seed(cfg)
    result = pipeline.run(cfg, make=lambda url, spec: pytest.fail("no judge should be built"))
    assert result.skipped and result.judged == 0


def test_judges_newest_first_up_to_the_limit_and_defers_the_rest(tmp_path):
    cfg = _cfg(tmp_path, judge_model="m", judge_urls=("http://a",))
    _seed(cfg, n=3)
    made: list = []
    result = pipeline.run(cfg, limit=2, make=_make({"http://a": []}, made))
    assert (result.judged, result.deferred) == (2, 1)
    assert [r[0] for r in _incidents(cfg)] == ["f1", "f2"]
    assert pipeline.run(cfg, make=_make({"http://a": []}, made)).judged == 1  # the deferred one, next run
    assert pipeline.run(cfg, make=_make({"http://a": []}, made)).judged == 0  # nothing judged twice


def test_falls_back_to_the_next_endpoint_and_defers_when_all_are_down(tmp_path):
    cfg = _cfg(tmp_path, judge_model="m", judge_urls=("http://a", "http://b"))
    _seed(cfg, n=2)
    gone = [_down()] * (pipeline.RETRIES + 1)
    result = pipeline.run(cfg, make=_make({"http://a": list(gone), "http://b": []}, []), recover=lambda: None)
    assert (result.judged, result.endpoint) == (2, "http://b")
    assert {r[1] for r in _incidents(cfg)} == {"http://b"}

    cfg2 = _cfg(tmp_path / "two", judge_model="m", judge_urls=("http://a",))
    _seed(cfg2, n=2)
    result = pipeline.run(cfg2, make=_make({"http://a": list(gone)}, []), recover=lambda: None)
    assert (result.judged, result.deferred) == (0, 2) and result.errors


def test_a_crash_is_waited_out_and_retried_on_the_same_endpoint(tmp_path):
    cfg = _cfg(tmp_path, judge_model="m", judge_urls=("http://a",))
    _seed(cfg, n=3)
    crash = JudgeResult({}, False, "http 500", 0.0, "m")
    recovered: list = []
    result = pipeline.run(cfg, make=_make({"http://a": [_ok(0.9), crash, crash]}, []),
                          recover=lambda: recovered.append(1))
    assert (result.judged, result.deferred, len(recovered)) == (3, 0, 2)


def test_a_permanent_error_is_not_retried(tmp_path):
    cfg = _cfg(tmp_path, judge_model="m", judge_urls=("http://a",))
    _seed(cfg, n=2)
    gone = JudgeResult({}, False, "http 404", 0.0, "m")
    result = pipeline.run(cfg, make=_make({"http://a": [gone]}, []), recover=lambda: pytest.fail("no retry"))
    assert (result.judged, result.deferred) == (0, 2)


def test_recover_reloads_a_crashed_model(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline.time, "sleep", lambda s: None)
    calls: list = []

    def lms(*args):
        calls.append(args[0])
        return "[]"  # nothing loaded: the crash took the model with it
    pipeline._recover(_cfg(tmp_path, judge_model="m", judge_load=True), lms)
    assert calls == ["ps", "load"]


def test_a_bad_answer_is_retried_next_run_and_the_same_window_is_judged_once(tmp_path):
    cfg = _cfg(tmp_path, judge_model="m", judge_urls=("http://a",))
    _seed(cfg, n=2, same_window=True)
    bad = JudgeResult({}, False, "invalid json: nope", 0.1, "m")
    made: list = []
    result = pipeline.run(cfg, make=_make({"http://a": [bad]}, made))
    assert (result.failed, result.judged, result.cached) == (1, 1, 0)  # f1 (newest) got a bad answer; f0 judged
    result = pipeline.run(cfg, make=_make({"http://a": []}, made))
    assert (result.failed, result.judged, result.cached) == (0, 0, 1)  # f1's window was already judged via f0
    assert [(r[0], r[1]) for r in _incidents(cfg)] == [("f0", "http://a"), ("f1", "cache")]
    assert sum(len(j.windows) for j in made) == 2


def test_report_shows_the_judge_and_confirmation_rate(tmp_path):
    cfg = _cfg(tmp_path, judge_model="m", judge_urls=("http://a",))
    _seed(cfg, n=2)
    pipeline.run(cfg, make=_make({"http://a": [_ok(0.9), _ok(0.1, "not-a-problem")]}, []))
    text = report.build(cfg, datetime(2026, 10, 13, 5, tzinfo=timezone.utc))
    assert "Judge: `m`" in text and "**0 deferred**" in text
    assert "| tool_error | 0 | 0 | 2 | 50% of 2 |" in text


def test_nothink_spec_turns_reasoning_off():
    judge = pipeline.make_judge("http://a", "qwen3.5-9b+nothink")
    assert judge.model == "qwen3.5-9b" and judge.extra_body["reasoning_effort"] == "none"
    thinking = pipeline.make_judge("http://a", "gemma")
    assert "reasoning_effort" not in thinking.extra_body
    assert thinking.extra_body["max_tokens"] >= 8000  # thinking models reason for 3k-7k tokens before answering


class Scripted:
    def __init__(self, name, ps):
        self.name = name
        self.ps = list(ps)
        self.calls = 0

    def ask(self, window, questions):
        self.calls += 1
        return _ok(self.ps.pop(0))


def test_mixed_judge_escalates_only_when_the_first_judge_is_unsure():
    from agent_lore.judge.mixed import MixedJudge
    jev, grok = Scripted("jev", [0.1, 0.6, 0.6]), Scripted("grok", [0.3, 0.2])
    judge = MixedJudge(jev, grok, escalate_at=0.4, confirm_at=0.25)
    low = judge.ask("w", [])
    assert low.answers["confirmed"] is False and grok.calls == 0 and judge.stage == "jev"
    assert judge.ask("w", []).answers["confirmed"] is True and judge.stage == "jev+grok"  # grok 0.3 >= 0.25
    assert judge.ask("w", []).answers["confirmed"] is False  # grok 0.2
    assert grok.calls == 2


def test_mixed_mode_stores_the_cascades_verdict_and_the_report_counts_it(tmp_path):
    cfg = _cfg(tmp_path, judge_mode="mixed", judge_escalate_at=0.4, judge_confirm_at=0.25)
    _seed(cfg, n=2)
    from agent_lore.judge.mixed import MixedJudge
    mixed = MixedJudge(Scripted("jev", [0.6, 0.1]), Scripted("grok", [0.3]), 0.4, 0.25)
    result = pipeline.run(cfg, make=lambda url, spec: pytest.fail("no LM Studio judge in mixed mode"),
                          make_mixed=lambda c: mixed)
    assert result.judged == 2
    con = connect(cfg)
    rows = con.execute("SELECT flag_id, judge, endpoint, confirmed FROM incidents ORDER BY flag_id").fetchall()
    con.close()
    assert rows == [("f0", cfg.judge_name, "jev", False), ("f1", cfg.judge_name, "jev+grok", True)]
    text = report.build(cfg, datetime(2026, 10, 13, 5, tzinfo=timezone.utc))
    assert "| tool_error | 0 | 0 | 2 | 50% of 2 |" in text


def test_mixed_mode_without_a_jev_key_defers_everything(tmp_path, monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    cfg = _cfg(tmp_path, judge_mode="mixed")
    _seed(cfg, n=2)
    result = pipeline.run(cfg)
    assert (result.judged, result.deferred) == (0, 2) and "TYPESAFE_API_KEY" in result.errors[0]


def test_local_mode_confirms_at_the_configured_cutoff(tmp_path):
    cfg = _cfg(tmp_path, judge_model="m", judge_urls=("http://a",), judge_confirm_at=0.1)
    _seed(cfg, n=1)
    pipeline.run(cfg, make=_make({"http://a": [_ok(0.2)]}, []))
    con = connect(cfg)
    assert con.execute("SELECT confirmed FROM incidents").fetchone() == (True,)
    con.close()


def test_judge_load_loads_with_enough_context_and_unloads_only_what_it_loaded(tmp_path):
    cfg = _cfg(tmp_path, judge_model="qwen/qwen3.8-27b", judge_urls=("http://a",), judge_load=True)
    _seed(cfg, n=1)
    calls = []

    def lms(*args):
        calls.append(args)
        return "[]" if args[0] == "ps" else ""

    pipeline.run(cfg, make=_make({"http://a": []}, []), lms=lms)
    assert ("load", "qwen/qwen3.8-27b", "-c", str(pipeline.CONTEXT_TOKENS), "--gpu", "max", "--parallel", "1", "-y",
            "--identifier", "qwen/qwen3.8-27b") in calls
    assert calls[-1] == ("unload", "qwen/qwen3.8-27b")

    calls.clear()
    already = lambda *args: (calls.append(args), '[{"identifier": "qwen/qwen3.8-27b"}]')[1]
    pipeline.run(cfg, make=_make({"http://a": []}, []), lms=already)
    assert [c[0] for c in calls] == ["ps"]  # someone else loaded it: leave it alone


def test_a_failed_load_judges_nothing_and_says_why(tmp_path):
    cfg = _cfg(tmp_path, judge_model="m", judge_urls=("http://a",), judge_load=True)
    _seed(cfg, n=1)

    def lms(*args):
        if args[0] == "load":
            raise RuntimeError("not enough memory")
        return "[]"

    result = pipeline.run(cfg, make=_make({"http://a": []}, []), lms=lms)
    assert result.judged == 0 and "not enough memory" in result.errors[0]


def test_skipped_rules_are_never_judged_or_deferred(tmp_path):
    cfg = _cfg(tmp_path, judge_model="m", judge_urls=("http://a",))
    _seed(cfg, n=2)
    con = connect(cfg)
    con.execute("UPDATE flags SET rule = 'token_hog' WHERE flag_id = 'f1'")
    con.close()
    made: list = []
    result = pipeline.run(cfg, limit=5, make=_make({"http://a": []}, made))
    assert (result.judged, result.deferred) == (1, 0)
    assert [r[0] for r in _incidents(cfg)] == ["f0"]


def test_a_time_budget_stops_the_run_and_defers_the_rest(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, judge_model="m", judge_urls=("http://a",), judge_max_minutes=10)
    _seed(cfg, n=4)
    clock = iter([0, 0, 300, 700, 700, 700])  # t0, then one reading per flag: 0, 300, then past 10 minutes
    monkeypatch.setattr(pipeline.time, "monotonic", lambda: next(clock))
    result = pipeline.run(cfg, make=_make({"http://a": []}, []))
    assert (result.judged, result.deferred) == (2, 2)


def test_no_budget_means_no_time_limit(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, judge_model="m", judge_urls=("http://a",))
    _seed(cfg, n=3)
    monkeypatch.setattr(pipeline.time, "monotonic", lambda: 10**9)
    assert pipeline.run(cfg, make=_make({"http://a": []}, [])).judged == 3


def test_a_flag_that_keeps_failing_is_set_aside_after_three_runs(tmp_path):
    cfg = _cfg(tmp_path, judge_model="m", judge_urls=("http://a",))
    _seed(cfg, n=2)
    bad = lambda: JudgeResult({}, False, 'http 400: {"error":"terminated"}', 0.1, "m")  # noqa: E731
    for run in range(pipeline.MAX_TRIES):
        result = pipeline.run(cfg, make=_make({"http://a": [bad()]}, []))
        assert result.failed == 1, run
    # the failing flag is f1 (newest); from now on only f0 is looked at
    made: list = []
    result = pipeline.run(cfg, make=_make({"http://a": []}, made))
    assert (result.failed, result.judged) == (0, 0)  # f0 was judged in the first run
    con = connect(cfg)
    assert pipeline.set_aside(con, cfg.judge_name) == 1
    assert [r[0] for r in _incidents(cfg)] == ["f0"]


def _text(cfg, sql):
    con = connect(cfg)
    try:
        con.execute(sql)
    finally:
        con.close()


def test_a_changed_excerpt_is_judged_again_and_older_verdicts_are_adopted_first(tmp_path):
    cfg = _cfg(tmp_path, judge_model="m", judge_urls=("http://a",))
    _seed(cfg, n=2)
    made = []
    pipeline.run(cfg, make=_make({"http://a": [_ok(0.9), _ok(0.9)]}, made))
    # a verdict from before excerpts were tracked: taken as current, not judged again
    _text(cfg, "UPDATE incidents SET tracked = NULL, window_sha = 'old'")
    assert pipeline.run(cfg, make=_make({"http://a": []}, made)).judged == 0
    _text(cfg, "UPDATE turns SET text = text || ' (that failure was on purpose)'")
    again = pipeline.run(cfg, make=_make({"http://a": [_ok(0.1), _ok(0.1)]}, made))
    assert again.judged == 2
    assert [row for row in _incidents(cfg) if 0.9 in row] == []


def test_a_new_cutoff_applies_to_stored_verdicts(tmp_path):
    cfg = _cfg(tmp_path, judge_model="m", judge_urls=("http://a",), judge_confirm_at=0.5)
    _seed(cfg, n=1)
    pipeline.run(cfg, make=_make({"http://a": [_ok(0.6)]}, []))
    pipeline.run(_cfg(tmp_path, judge_model="m", judge_urls=("http://a",), judge_confirm_at=0.9), make=_make({"http://a": []}, []))
    con = connect(cfg)
    try:
        assert con.execute("SELECT confirmed FROM incidents").fetchall() == [(False,)]
    finally:
        con.close()
