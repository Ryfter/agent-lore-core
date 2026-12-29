"""Tier 2 (docs/architecture.md): a model judges each flag's window and the answer is stored in `incidents`.

Off until a judge is set in the config (`judge_mode`, see config.py): "local" runs `judge_model` on LM Studio,
"mixed" runs Jev and then the Grok CLI. Both were chosen on the gold set.
Rules in `judge_skip_rules` are never judged (token_hog, interrupt and long_session by default). Bounded: at most `judge_max_per_run` flags a run, newest first; the rest wait for the next run and are reported
as deferred. An endpoint that is down moves on to the next one in `judge_urls` (local mode); if all are down,
the run stops and every unjudged flag stays deferred. Nothing is dropped. `confirmed` records whether the judge
called it a real problem (local: p >= judge_confirm_at; mixed: decided by the cascade).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone

import duckdb

from agent_lore.config import Config
from agent_lore.db import connect
from agent_lore.modelload import CONTEXT_TOKENS as CONTEXT_TOKENS  # re-exported: eval/sweep.py imports it here
from agent_lore.modelload import ensure_loaded as _ensure_loaded, lms as _lms
from agent_lore.detect import build_window
from agent_lore.judge.base import Judge, JudgeResult
from agent_lore.judge.grokcli import GrokCLIJudge
from agent_lore.judge.jev import JevJudge
from agent_lore.judge.lmstudio import LMStudioJudge
from agent_lore.judge.mixed import MixedJudge
from agent_lore.judge.questions import STANDARD_QUESTIONS

# Bump when the questions or the window format change: old answers then stop counting as current.
PROMPT_VERSION = "v1-" + hashlib.sha256(
    json.dumps([(q.key, q.kind, q.instructions, q.options) for q in STANDARD_QUESTIONS]).encode()
).hexdigest()[:8]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS incidents (
    flag_id TEXT,
    judge TEXT,
    prompt_version TEXT,
    window_sha TEXT,
    confirmed_p DOUBLE,
    category TEXT,
    cost INT,
    root_cause TEXT,
    endpoint TEXT,
    latency_s DOUBLE,
    judged_at TIMESTAMPTZ,
    PRIMARY KEY (flag_id, judge, prompt_version)
)
"""
_COLUMNS = "ALTER TABLE incidents ADD COLUMN IF NOT EXISTS confirmed BOOLEAN"
# True once `window_sha` is checked against the flag's current excerpt. Older verdicts are adopted as current.
_TRACKED = "ALTER TABLE incidents ADD COLUMN IF NOT EXISTS tracked BOOLEAN"

# Errors that mean "this endpoint is unavailable", as opposed to "this model gave a bad answer".
_DOWN = ("ConnectError", "ConnectTimeout", "ReadTimeout", "RemoteProtocolError", "http 5", "http 401", "http 403",
         "http 404", "FileNotFoundError", "TimeoutExpired", "TYPESAFE_API_KEY")
# Down for good: retrying won't help. Anything else down (a crash, a timeout) gets RETRIES more tries on the same
# endpoint, RECOVER_S apart and with the model reloaded, before the run gives up on it: a single LM Studio "Channel
# Error" would otherwise end the whole run.
_PERMANENT = ("http 401", "http 403", "http 404", "FileNotFoundError", "TYPESAFE_API_KEY")
RETRIES = 3
RECOVER_S = 60


@dataclass
class JudgeRun:
    judged: int = 0
    cached: int = 0
    failed: int = 0
    deferred: int = 0
    endpoint: str | None = None
    skipped: str | None = None
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        out = {"judged": self.judged, "cached": self.cached, "failed": self.failed, "deferred": self.deferred,
               "endpoint": self.endpoint}
        if self.skipped:
            out["skipped"] = self.skipped
        if self.errors:
            out["errors"] = self.errors[:5]
        return out


_FAILURES = """CREATE TABLE IF NOT EXISTS judge_failures (
    flag_id TEXT, judge TEXT, prompt_version TEXT, tries INT, last_error TEXT, last_at TIMESTAMPTZ,
    PRIMARY KEY (flag_id, judge, prompt_version))"""
# A flag whose answer is bad this many runs in a row is set aside (a window that crashes the model fails the same
# way every week and would be retried forever); it stays in the report as "set aside".
MAX_TRIES = 3


def ensure_schema(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(_SCHEMA)
    con.execute(_COLUMNS)
    con.execute(_TRACKED)
    con.execute(_FAILURES)


def set_aside(con: duckdb.DuckDBPyConnection, judge: str) -> int:
    return con.execute("SELECT count(*) FROM judge_failures WHERE judge = ? AND prompt_version = ? AND tries >= ?",
                       [judge, PROMPT_VERSION, MAX_TRIES]).fetchone()[0]


def _failed(con, flag_id: str, judge: str, error: str | None) -> None:
    con.execute(
        """INSERT INTO judge_failures VALUES (?, ?, ?, 1, ?, ?)
           ON CONFLICT (flag_id, judge, prompt_version) DO UPDATE SET tries = judge_failures.tries + 1,
               last_error = excluded.last_error, last_at = excluded.last_at""",
        [flag_id, judge, PROMPT_VERSION, (error or "")[:300], datetime.now(timezone.utc)])


# Thinking models (qwen3.5) reason for 3k-7k tokens on a window before answering, and ignore
# reasoning_effort "low"; a 3,000-token budget cut off most of their answers. The model needs a
# context of at least CONTEXT_TOKENS (a window is up to ~5k tokens), and a slow answer needs a long timeout.
THINK_MAX_TOKENS = 12000
TIMEOUT_S = 600


def request_extra(nothink: bool) -> dict:
    return {"max_tokens": 1500, "reasoning_effort": "none"} if nothink else {"max_tokens": THINK_MAX_TOKENS}


def make_judge(url: str, spec: str) -> Judge:
    """`model` or `model+nothink` (reasoning off, for thinking models), as in eval-sweep."""
    nothink = spec.endswith("+nothink")
    return LMStudioJudge(url, spec.removesuffix("+nothink"), timeout_s=TIMEOUT_S, extra_body=request_extra(nothink))


def _down(result: JudgeResult) -> bool:
    return not result.ok and any(mark in (result.error or "") for mark in _DOWN)


def _store(con, flag_id: str, judge: str, sha: str, answers: dict, endpoint: str | None, latency: float,
           confirmed: bool | None) -> None:
    con.execute(
        """INSERT OR REPLACE INTO incidents (flag_id, judge, prompt_version, window_sha, confirmed_p, category, cost,
                                             root_cause, endpoint, latency_s, judged_at, confirmed, tracked)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, TRUE)""",
        [flag_id, judge, PROMPT_VERSION, sha, answers.get("real_problem"), answers.get("category"),
         answers.get("cost"), answers.get("root_cause"), endpoint, latency, datetime.now(timezone.utc), confirmed],
    )


class _Unavailable:
    """Stands in for a judge that can't run (e.g. a missing API key); every answer reads as "down"."""

    def __init__(self, name: str, error: str):
        self.name = name
        self.error = error

    def ask(self, window, questions) -> JudgeResult:
        return JudgeResult({}, False, self.error, 0.0, self.name)


def _recover(cfg: Config, lms=None) -> None:
    """Between retries: wait, then reload the judge model if this run manages it (a crash can unload it)."""
    time.sleep(RECOVER_S)
    if cfg.judge_kind == "local" and cfg.judge_load:
        try:
            _ensure_loaded(cfg.judge_model.removesuffix("+nothink"), lms or _lms)
        except (RuntimeError, OSError, ValueError, subprocess.TimeoutExpired):
            pass  # the retry's own answer says whether the endpoint is back


@contextmanager
def _model_loaded(cfg: Config, lms=None, model: str | None = None):
    """judge_load: load judge_model with a CONTEXT_TOKENS context for the run, and unload it afterwards if this
    run loaded it. Loaded on demand instead, LM Studio would use its default context, too small for a window."""
    lms = lms or _lms
    model = model or cfg.judge_model.removesuffix("+nothink")
    if not (cfg.judge_kind == "local" and cfg.judge_load):
        yield
        return
    loaded = _ensure_loaded(model, lms)
    try:
        yield
    finally:
        if not loaded:
            try:
                lms("unload", model)
            except Exception:
                pass


def make_mixed(cfg: Config) -> Judge:
    key = os.environ.get("TYPESAFE_API_KEY")
    if not key:
        return _Unavailable("jev-latest", "TYPESAFE_API_KEY is not set")
    return MixedJudge(JevJudge(key), GrokCLIJudge(), cfg.judge_escalate_at, cfg.judge_confirm_at)


def run(cfg: Config, limit: int | None = None, make=make_judge, make_mixed=make_mixed, lms=None,
        recover=None) -> JudgeRun:
    result = JudgeRun()
    if not cfg.judge_name:
        result.skipped = "no judge in the config (judge_mode / judge_model, chosen on the gold set)"
        return result
    try:
        with _model_loaded(cfg, lms):
            return _run(cfg, result, limit, make, make_mixed, recover or (lambda: _recover(cfg, lms)))
    except (RuntimeError, OSError, ValueError, subprocess.TimeoutExpired) as exc:
        result.errors.append(f"loading {cfg.judge_model}: {exc}")
        return result


def _window_sha(con, sid: str, turn_from: int, turn_to: int) -> tuple[str, str]:
    window = build_window(con, sid, turn_from, turn_to)
    return window, hashlib.sha256(window.encode("utf-8")).hexdigest()


def _drop_stale(con: duckdb.DuckDBPyConnection, name: str) -> None:
    """Forget verdicts, and past failures, for flags whose excerpt is no longer the one the judge read. Done before
    the run limit, so a verdict waiting to be judged again never counts in patterns or reports."""
    rows = con.execute(
        """SELECT i.flag_id, f.sid, f.turn_from, f.turn_to, i.window_sha, i.tracked
           FROM incidents i JOIN flags f USING (flag_id)
           WHERE i.judge = ? AND i.prompt_version = ?""",
        [name, PROMPT_VERSION]).fetchall()
    con.execute("BEGIN TRANSACTION")
    for flag_id, sid, turn_from, turn_to, stored, tracked in rows:
        _, sha = _window_sha(con, sid, turn_from, turn_to)
        if not tracked:
            con.execute("UPDATE incidents SET window_sha = ?, tracked = TRUE "
                        "WHERE flag_id = ? AND judge = ? AND prompt_version = ?", [sha, flag_id, name, PROMPT_VERSION])
        elif sha != stored:
            for table in ("incidents", "judge_failures"):
                con.execute(f"DELETE FROM {table} WHERE flag_id = ? AND judge = ? AND prompt_version = ?",
                            [flag_id, name, PROMPT_VERSION])
    con.execute("COMMIT")


def _run(cfg: Config, result: JudgeRun, limit: int | None, make, make_mixed, recover) -> JudgeRun:
    name = cfg.judge_name
    limit = cfg.judge_max_per_run if limit is None else limit
    con = connect(cfg)
    try:
        ensure_schema(con)
        if cfg.judge_kind == "local":  # the cutoff may have changed since these were stored
            con.execute("UPDATE incidents SET confirmed = confirmed_p >= ? "
                        "WHERE judge = ? AND prompt_version = ? AND confirmed_p IS NOT NULL",
                        [cfg.judge_confirm_at, name, PROMPT_VERSION])
        _drop_stale(con, name)
        todo = con.execute(
            """SELECT f.flag_id, f.sid, f.turn_from, f.turn_to FROM flags f
               WHERE NOT EXISTS (SELECT 1 FROM incidents i WHERE i.flag_id = f.flag_id
                                 AND i.judge = ? AND i.prompt_version = ?)
                 AND NOT list_contains(?, f.rule)
                 AND NOT EXISTS (SELECT 1 FROM judge_failures x WHERE x.flag_id = f.flag_id AND x.judge = ?
                                 AND x.prompt_version = ? AND x.tries >= ?)
               ORDER BY f.created_at DESC, f.flag_id""",
            [name, PROMPT_VERSION, list(cfg.judge_skip_rules), name, PROMPT_VERSION, MAX_TRIES],
        ).fetchall()
        if cfg.judge_kind == "mixed":
            judges = [("mixed", make_mixed(cfg))]
        else:
            urls = list(cfg.judge_urls) or [cfg.lmstudio_url]
            judges = [(url, make(url, cfg.judge_model)) for url in urls]
        strikes = 0  # downs in a row on the current endpoint
        budget_s = cfg.judge_max_minutes * 60
        t0 = time.monotonic()
        for index, (flag_id, sid, turn_from, turn_to) in enumerate(todo):
            if index >= limit or not judges or (budget_s and time.monotonic() - t0 >= budget_s):
                result.deferred = len(todo) - index
                break
            window, sha = _window_sha(con, sid, turn_from, turn_to)
            hit = con.execute(
                """SELECT confirmed_p, category, cost, root_cause, confirmed FROM incidents
                   WHERE window_sha = ? AND judge = ? AND prompt_version = ? LIMIT 1""",
                [sha, name, PROMPT_VERSION],
            ).fetchone()
            if hit:
                answers = dict(zip(("real_problem", "category", "cost", "root_cause"), hit[:4], strict=True))
                _store(con, flag_id, name, sha, answers, "cache", 0.0, hit[4])
                result.cached += 1
                continue
            while judges:
                url, judge = judges[0]
                answer = judge.ask(window, STANDARD_QUESTIONS)
                if _down(answer):
                    result.errors.append(f"{url}: {answer.error}")
                    strikes += 1
                    if strikes <= RETRIES and not any(m in (answer.error or "") for m in _PERMANENT):
                        recover()  # then the same flag, same endpoint
                        continue
                    judges.pop(0)  # try the next endpoint for this and every later flag
                    strikes = 0
                    continue
                strikes = 0
                if answer.ok:
                    confirmed = answer.answers.get("confirmed")
                    if confirmed is None:
                        confirmed = float(answer.answers.get("real_problem") or 0.0) >= cfg.judge_confirm_at
                    endpoint = getattr(judge, "stage", "") or url
                    _store(con, flag_id, name, sha, answer.answers, endpoint, answer.latency_s, bool(confirmed))
                    result.judged += 1
                    result.endpoint = url
                else:
                    result.failed += 1  # a bad answer; the flag stays unjudged and is retried next run
                    result.errors.append(f"{flag_id}: {answer.error}")
                    _failed(con, flag_id, name, answer.error)
                break
            else:
                result.deferred = len(todo) - index
                break
        return result
    finally:
        con.close()
