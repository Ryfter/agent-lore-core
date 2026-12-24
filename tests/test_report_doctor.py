import json
import os
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import duckdb
import pytest

from agent_lore import doctor, report, runlog
from agent_lore.cli import main
from agent_lore.config import Config
from agent_lore.db import connect, db_path
from agent_lore.diary_select import gather, local_day
from tests.diary_seed import seed

NOW = datetime(2026, 10, 13, 5, 30, tzinfo=timezone.utc)  # a Monday-night run, in UTC


@pytest.fixture
def cfg(tmp_path):
    return Config(machine="archive-host", data_dir=tmp_path, dev_roots=[])


def _archive(cfg, machine, week, age_days):
    path = cfg.data_dir / "archive" / machine / f"{week}.tar.zst"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    stamp = (NOW - timedelta(days=age_days)).timestamp()
    os.utime(path, (stamp, stamp))


def _seed(cfg):
    con = connect(cfg)
    recent = (NOW - timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    old = (NOW - timedelta(days=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
    con.execute("INSERT INTO sessions (sid, agent, machine, started_at, ended_at, n_turns) VALUES "
                "('a', 'claude_code', 'archive-host', ?, ?, 3), ('b', 'codex', 'laptop', ?, ?, 2)", [recent, recent, old, old])
    con.execute("INSERT INTO turns (sid, seq, role, user_kind, text) VALUES "
                "('a', 0, 'user', 'human', 'fix it'), ('a', 1, 'assistant', NULL, 'ok'), ('b', 0, 'user', 'human', 'hi')")
    evidence = json.dumps({"tool": "Bash", "error": "Exit code 1\nnpm ERR! missing script: build"})
    con.execute("INSERT INTO flags (flag_id, rule, sid, turn_from, turn_to, severity, evidence) VALUES "
                "('f1', 'tool_error', 'a', 1, 1, 2, ?), ('f2', 'tool_error', 'b', 0, 0, 2, ?)", [evidence, evidence])
    con.close()


def test_report_covers_health_machines_rules_and_repeats(cfg):
    _seed(cfg)
    _archive(cfg, "archive-host", "2026-W42", 0)
    _archive(cfg, "laptop", "2026-W40", 15)
    runlog.record(cfg, "ingest", True, {"sessions": 2}, NOW - timedelta(hours=1))
    path = report.write(cfg, NOW)
    text = path.read_text(encoding="utf-8")
    assert path.name == "2026-W42.md"
    assert "| ingest | ok (1 run) |" in text and "| collect | never run here |" in text
    assert "| laptop | **missed** (15 days) | 2026-W40 |" in text
    assert "| archive-host | checked in | 2026-W42 |" in text
    assert "| archive-host | claude_code | 1 | 1 |" in text  # only the session active this week
    assert "| tool_error | 1 | 1 | 2 | — | claude_code 1 |" in text
    assert "| permission_denied | 0 | 0 | 0 | — | — |" in text
    assert "Judge (tier 2): off" in text  # every rule is listed, even with no flags
    assert "| 1 | Bash | npm ERR! missing script: build |" in text  # the generic "Exit code" line is skipped


def test_report_scrubs_error_text(cfg):
    _seed(cfg)
    con = connect(cfg)
    secret = "sk-ant-api03-" + "A" * 40
    con.execute("INSERT INTO flags (flag_id, rule, sid, turn_from, turn_to, severity, evidence) VALUES "
                "('f3', 'permission_denied', 'a', 1, 1, 2, ?)", [json.dumps({"tool": "Bash", "error": f"denied by hook: {secret}"})])
    con.close()
    assert secret not in report.build(cfg, NOW)


def test_runlog_records_stage_commands_from_the_cli(tmp_path):
    conf = tmp_path / "config.toml"
    data = tmp_path / "data"
    conf.write_text(f'machine = "laptop"\ndata_dir = "{data.as_posix()}"\ndev_roots = []\n')
    main(["--config", str(conf), "detect"])
    rows = runlog.recent(Config(machine="laptop", data_dir=data, dev_roots=[]))
    assert [(r["command"], r["ok"], r["machine"]) for r in rows] == [("detect", True, "laptop")]
    assert isinstance(rows[0]["result"], dict)


def test_runlog_skips_bad_lines_and_old_runs(cfg):
    runlog.record(cfg, "collect", True, {}, NOW - timedelta(days=10))
    runlog.record(cfg, "archive", False, "boom", NOW - timedelta(days=1))
    with runlog.runs_path(cfg).open("a", encoding="utf-8") as fh:
        fh.write("not json\n")
    assert [r["command"] for r in runlog.recent(cfg, 7, NOW)] == ["archive"]
    assert set(runlog.last_by_stage(cfg, now=NOW)) == {"collect", "archive"}


def test_doctor_flags_a_failed_stage_and_a_producer_that_missed_a_week(cfg, monkeypatch):
    monkeypatch.setattr(doctor, "_schedule", lambda: doctor.Check("schedule", "ok", "stub"))
    (cfg.data_dir / "raw" / "archive-host").mkdir(parents=True)
    _archive(cfg, "archive-host", "2026-W42", 0)
    _archive(cfg, "laptop", "2026-W40", 15)
    for stage in ("collect", "archive", "unpack", "ingest", "report"):
        runlog.record(cfg, stage, True, {}, NOW - timedelta(hours=2))
    runlog.record(cfg, "detect", False, "boom", NOW - timedelta(hours=1))
    checks = {c.name: c for c in doctor.run(cfg, NOW, network=False)}
    assert checks["last detect"].status == "fail"
    assert checks["last ingest"].status == "ok"
    assert checks["check-in laptop"].status == "fail" and checks["check-in archive-host"].status == "ok"
    assert checks["database"].status == "warn"  # no lore.duckdb yet
    assert doctor.failed(list(checks.values()))


def test_doctor_on_a_producer_checks_push_not_ingest(cfg, monkeypatch):
    monkeypatch.setattr(doctor, "_schedule", lambda: doctor.Check("schedule", "ok", "stub"))
    producer = Config(machine="laptop", data_dir=cfg.data_dir, dev_roots=[], archive_host="user@archive-host")
    names = [c.name for c in doctor.run(producer, NOW, network=False)]
    assert "last push" in names and "last ingest" not in names
    assert not any(n.startswith("check-in") for n in names)


def test_report_shows_when_each_machines_archive_was_unpacked(cfg):
    _seed(cfg)
    _archive(cfg, "laptop", "2026-W42", 1)
    from agent_lore.collect import open_state
    state = open_state(cfg)
    state.execute("CREATE TABLE unpacked (archive TEXT PRIMARY KEY, sha256 TEXT, files INT, unpacked_at TIMESTAMPTZ)")
    state.execute("INSERT INTO unpacked VALUES ('archive/laptop/2026-W42.tar.zst', 'x', 3, ?)", [NOW - timedelta(hours=2)])
    state.close()
    assert "| laptop | checked in | 2026-W42 | 2026-W42.tar.zst (2026-10-13) |" in report.build(cfg, NOW)


def test_doctor_checks_the_mixed_judges_key_and_cli(cfg, monkeypatch, tmp_path):
    monkeypatch.setattr(doctor, "_schedule", lambda: doctor.Check("schedule", "ok", "stub"))
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.setattr(doctor.shutil, "which", lambda name: None)
    conf = tmp_path / "config.toml"
    conf.write_text(f'machine = "archive-host"\ndata_dir = "{cfg.data_dir.as_posix()}"\ndev_roots = []\n'
                    'judge_mode = "mixed"\njudge_escalate_at = 0.4\njudge_confirm_at = 0.25\n')
    from agent_lore.config import load
    mixed = load(conf)
    assert (mixed.judge_kind, mixed.judge_confirm_at, mixed.judge_name) == ("mixed", 0.25, "mixed:jev>grok-cli@0.4")
    checks = {c.name: c for c in doctor.run(mixed, NOW, network=False)}
    assert checks["jev key"].status == "fail" and checks["grok cli"].status == "fail"
    assert "last judge" in checks


def _stub_schedule(monkeypatch):
    monkeypatch.setattr(doctor, "_schedule", lambda: doctor.Check("schedule", "ok", "stub"))


def test_doctor_reports_opencode_db_and_claude_desktop_folder_by_presence(cfg, monkeypatch, tmp_path):
    _stub_schedule(monkeypatch)
    home = tmp_path / "home"
    db = home / ".local" / "share" / "opencode" / "opencode.db"
    db.parent.mkdir(parents=True)
    db.write_bytes(b"SECRET-DO-NOT-READ")
    desktop = home / "Library" / "Application Support" / "Claude"
    desktop.mkdir(parents=True)
    monkeypatch.setattr(doctor.Path, "home", classmethod(lambda cls: home))
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    monkeypatch.setattr(doctor.sys, "platform", "darwin")
    checks = {c.name: c for c in doctor.run(cfg, NOW, network=False)}
    assert checks["source opencode"].status == "ok" and str(db) in checks["source opencode"].detail
    assert checks["source claude desktop"].status == "ok" and str(desktop) in checks["source claude desktop"].detail
    assert "SECRET" not in checks["source opencode"].detail  # presence only, never contents


def test_doctor_marks_missing_sources_warn_and_lists_every_path_it_checked(cfg, monkeypatch, tmp_path):
    _stub_schedule(monkeypatch)
    home = tmp_path / "home"
    home.mkdir()
    xdg = tmp_path / "xdg"
    monkeypatch.setattr(doctor.Path, "home", classmethod(lambda cls: home))
    monkeypatch.setenv("XDG_DATA_HOME", str(xdg))
    monkeypatch.setattr(doctor.sys, "platform", "win32")
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    checks = {c.name: c for c in doctor.run(cfg, NOW, network=False)}
    oc, cd = checks["source opencode"], checks["source claude desktop"]
    assert oc.status == "warn" and cd.status == "warn"
    # XDG_DATA_HOME first, then the %USERPROFILE%\.local\share fallback; both named.
    assert str(xdg / "opencode" / "opencode.db") in oc.detail
    assert str(home / ".local" / "share" / "opencode" / "opencode.db") in oc.detail
    assert oc.detail.index(str(xdg)) < oc.detail.index(str(home))
    assert str(tmp_path / "appdata" / "Claude") in cd.detail
    assert not doctor.failed(list(checks.values()))  # a missing source is never a failure


# 17:00 UTC is the same calendar day from UTC-12 through UTC+6. Noon UTC stays on that
# date through UTC+11, and a one-day shift (UTC+12 to UTC+14) still leaves the fixture's
# gap: 12 days back stays inside the 14-day diary window, 16 days back stays outside.
DIARY_NOW = datetime(2026, 10, 13, 17, 0, tzinfo=timezone.utc)


def _quiet_doctor(monkeypatch, tmp_path):
    _stub_schedule(monkeypatch)
    monkeypatch.setattr(doctor.sys, "platform", "darwin")
    monkeypatch.setattr(doctor.Path, "home", classmethod(lambda cls: tmp_path / "home"))


def _turn(day, text):
    return [(f"{day}T12:00:00Z", "user", text), (f"{day}T12:05:00Z", "assistant", "done")]


def test_doctor_warns_for_an_unwritten_old_day_only_when_diary_enabled(cfg, monkeypatch, tmp_path):
    _quiet_doctor(monkeypatch, tmp_path)
    today = DIARY_NOW.astimezone().date()
    older = (today - timedelta(days=12)).isoformat()
    inside = (today - timedelta(days=10)).isoformat()
    yesterday = (today - timedelta(days=1)).isoformat()
    outside = (today - timedelta(days=16)).isoformat()
    seed(cfg, "older", _turn(older, "oldest unwritten"))
    seed(cfg, "inside", _turn(inside, "also unwritten"))
    seed(cfg, "same", _turn(inside, "same day, second session"))
    seed(cfg, "yesterday", _turn(yesterday, "yesterday waits for tonight"))
    seed(cfg, "outside", _turn(outside, "older than the diary window"))
    warned = sorted({local_day(f"{older}T12:00:00Z"), local_day(f"{inside}T12:00:00Z")})
    assert len(warned) == 2
    assert all(day < yesterday for day in warned)
    assert local_day(f"{yesterday}T12:00:00Z") >= yesterday
    assert local_day(f"{outside}T12:00:00Z") < (today - timedelta(days=14)).isoformat()

    off = doctor.run(cfg, DIARY_NOW, network=False)
    assert not any(c.name in ("diary", "last index", "last diary") for c in off)

    enabled = replace(cfg, diary_enabled=True)
    checks = {c.name: c for c in doctor.run(enabled, DIARY_NOW, network=False)}
    assert checks["diary"].status == "warn"
    assert checks["diary"].detail == f"{len(warned)} day(s) still unwritten, oldest {warned[0]}"
    assert checks["last index"].status == "warn" and checks["last diary"].status == "warn"

    producer = replace(enabled, archive_host="user@archive-host")
    names = [c.name for c in doctor.run(producer, DIARY_NOW, network=False)]
    assert "diary" not in names and "last index" not in names and "last diary" not in names


def test_doctor_treats_a_missing_diary_table_as_no_rows(cfg, monkeypatch, tmp_path):
    _quiet_doctor(monkeypatch, tmp_path)
    today = DIARY_NOW.astimezone().date()
    day = (today - timedelta(days=10)).isoformat()
    seed(cfg, "s", _turn(day, "unwritten without a diary table"))
    con = connect(cfg)
    con.execute("DROP TABLE diary")
    con.close()
    enabled = replace(cfg, diary_enabled=True)
    checks = {c.name: c for c in doctor.run(enabled, DIARY_NOW, network=False)}
    assert checks["diary"].status == "warn"
    assert checks["diary"].detail == f"1 day(s) still unwritten, oldest {local_day(f'{day}T12:00:00Z')}"
    con = duckdb.connect(str(db_path(cfg)), read_only=True)
    try:
        still_there = con.execute(
            "SELECT 1 FROM information_schema.tables WHERE table_name = 'diary'").fetchone()
    finally:
        con.close()
    assert not still_there  # the check is read-only: it must not recreate the table


def test_doctor_skips_the_diary_check_when_the_database_is_locked(cfg, monkeypatch, tmp_path):
    _quiet_doctor(monkeypatch, tmp_path)
    today = DIARY_NOW.astimezone().date()
    seed(cfg, "s", _turn((today - timedelta(days=10)).isoformat(), "would warn if the file opened"))
    enabled = replace(cfg, diary_enabled=True)

    def locked(*_args, **_kwargs):
        raise duckdb.IOException("Could not set lock on file")

    monkeypatch.setattr(duckdb, "connect", locked)
    checks = doctor.run(enabled, DIARY_NOW, network=False)
    assert not any(c.name == "diary" for c in checks)


def test_doctor_does_not_warn_for_a_day_already_written(cfg, monkeypatch, tmp_path):
    _quiet_doctor(monkeypatch, tmp_path)
    today = DIARY_NOW.astimezone().date()
    seed(cfg, "s", _turn((today - timedelta(days=10)).isoformat(), "already written"))
    con = connect(cfg)
    try:
        found = gather(con, today - timedelta(days=14), today)
        assert len(found) == 1
        item = found[0]
        con.execute("INSERT INTO diary (sid, day, input_hash, summary) VALUES (?, ?, ?, ?)",
                    [item.sid, item.day, item.input_hash, '{"title": "t"}'])
    finally:
        con.close()
    enabled = replace(cfg, diary_enabled=True)
    checks = doctor.run(enabled, DIARY_NOW, network=False)
    assert not any(c.name == "diary" for c in checks)
    assert any(c.name == "last diary" for c in checks)


def test_doctor_warns_when_a_saved_day_is_still_pending(cfg, monkeypatch, tmp_path):
    _quiet_doctor(monkeypatch, tmp_path)
    today = DIARY_NOW.astimezone().date()
    day = (today - timedelta(days=10)).isoformat()
    seed(cfg, "s", _turn(day, "hash no longer matches"))
    con = connect(cfg)
    con.execute("INSERT INTO diary (sid, day, input_hash) VALUES ('s', ?, NULL)", [local_day(f"{day}T12:00:00Z")])
    con.close()
    enabled = replace(cfg, diary_enabled=True)
    checks = {c.name: c for c in doctor.run(enabled, DIARY_NOW, network=False)}
    assert checks["diary"].detail == f"1 day(s) still unwritten, oldest {local_day(f'{day}T12:00:00Z')}"


def test_doctor_diary_check_does_not_create_a_database(cfg, monkeypatch, tmp_path):
    _quiet_doctor(monkeypatch, tmp_path)
    enabled = replace(cfg, diary_enabled=True)
    doctor.run(enabled, DIARY_NOW, network=False)
    assert not db_path(cfg).exists()
