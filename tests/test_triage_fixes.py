"""Faults the blind guardrail tests found: secrets in error text, a lost context record, quiet failures, and
derived text that a scrubber change did not reach."""
import json
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timezone

import pytest

from agent_lore import cli, report, runlog
from agent_lore.collect import collect
from agent_lore.config import Config
from agent_lore.db import connect
from agent_lore.ingest import ingest
from agent_lore.judge import pipeline
from agent_lore.sources import SourceDef
from agent_lore.unpack import unpack

SECRET = "QzSyntheticTriageKeyFghJkl"
NOW = datetime(2026, 12, 1, tzinfo=timezone.utc)


def _cfg(tmp_path):
    return Config(machine="host", data_dir=tmp_path / "data", dev_roots=[])


def _config_file(tmp_path, cfg):
    path = tmp_path / "config.toml"
    path.write_text(f'machine = "{cfg.machine}"\ndata_dir = {json.dumps(cfg.data_dir.as_posix())}\ndev_roots = []\n',
                    encoding="utf-8")
    return ["--config", str(path)]


def test_run_log_and_report_hold_no_secret_from_an_error(tmp_path):
    cfg = _cfg(tmp_path)
    runlog.record(cfg, "archive", False, f"OSError: write failed; api_key={SECRET}", NOW)

    assert SECRET not in runlog.runs_path(cfg).read_text(encoding="utf-8")
    assert SECRET not in report.write(cfg, now=NOW).read_text(encoding="utf-8")


def test_report_cleans_a_line_logged_before_the_fix(tmp_path):
    cfg = _cfg(tmp_path)
    path = runlog.runs_path(cfg)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"at": NOW.isoformat(), "command": "archive", "ok": False,
                                "result": f"api_key={SECRET}"}) + "\n", encoding="utf-8")

    assert SECRET not in report.write(cfg, now=NOW).read_text(encoding="utf-8")


def test_crash_traceback_does_not_print_the_secret(tmp_path, monkeypatch, capsys):
    from agent_lore import archive

    def fail(*args, **kwargs):
        raise OSError(f"write failed; api_key={SECRET}")

    monkeypatch.setattr(archive, "archive_week", fail)
    with pytest.raises(SystemExit) as stop:
        cli.main([*_config_file(tmp_path, _cfg(tmp_path)), "archive"])

    err = capsys.readouterr().err
    assert stop.value.code == 1 and "write failed" in err and SECRET not in err


def _collect(tmp_path, cfg, files):
    root = tmp_path / "source"
    root.mkdir(exist_ok=True)
    for name, text in files.items():
        (root / name).write_text(text, encoding="utf-8")
    source = SourceDef("claude_code", dict.fromkeys(("win32", "linux", "darwin"), [str(root)]), ["*.jsonl"])
    assert not collect(cfg, [source], home=root).errors


def _line(text):
    return json.dumps({"type": "user", "sessionId": "s", "timestamp": NOW.isoformat(), "cwd": "/synthetic/demo",
                       "message": {"role": "user", "content": text}}) + "\n"


@pytest.mark.parametrize("broken,word", [("missing", "missing"), ("malformed", "unreadable")])
def test_ingest_names_the_file_it_could_not_read(tmp_path, broken, word):
    cfg = _cfg(tmp_path)
    _collect(tmp_path, cfg, {"broken.jsonl": _line("here before the problem")})
    raw = cfg.data_dir / "raw" / "host" / "claude_code" / "broken.jsonl"
    raw.unlink() if broken == "missing" else raw.write_bytes(b"{not a record\n")

    result = ingest(cfg)

    assert result["errors"] == 1
    assert "broken.jsonl" in result["failed_files"][0] and word in result["failed_files"][0]


def test_broken_context_manifest_keeps_the_good_record(tmp_path):
    cfg = _cfg(tmp_path)
    manifest = {"iso_week": "2025-W09", "files": [{"path": "/synthetic/AGENTS.md", "present": True}]}
    path = cfg.data_dir / "raw" / "host" / "_context" / "2025-W09.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(manifest), encoding="utf-8")
    from agent_lore.collect import open_state
    state = open_state(cfg)
    state.execute("INSERT INTO collected (machine, agent, rel_path, raw_path) VALUES ('host', '_context', ?, ?)",
                  [path.name, str(path)])
    state.close()
    assert ingest(cfg)["context_snapshots"] == 1

    path.write_text(json.dumps({"iso_week": "2025-W09", "files": [None]}), encoding="utf-8")
    result = ingest(cfg)

    assert result["errors"] == 1 and "2025-W09.json" in result["failed_files"][0]
    with closing(connect(cfg)) as con:
        kept, = con.execute("SELECT manifest FROM context_snapshots").fetchone()
    assert json.loads(kept) == manifest


@pytest.mark.parametrize("stage,result,ok", [
    ("judge", {"judged": 0, "failed": 3, "errors": ["x"]}, False),
    ("judge", {"judged": 5, "failed": 1, "errors": ["x"]}, True),
    ("diary", {"written": 0, "failed": 2}, False),
    ("diary", {"written": 4, "failed": 1}, True),
])
def test_a_run_where_nothing_succeeded_is_logged_as_failed(tmp_path, monkeypatch, stage, result, ok):
    cfg = _cfg(tmp_path)
    if stage == "judge":
        class Run:
            def as_dict(self):
                return result
        monkeypatch.setattr(pipeline, "run", lambda *a, **kw: Run())
    else:
        from agent_lore import diary
        monkeypatch.setattr(diary, "run", lambda *a, **kw: result)

    cli.main([*_config_file(tmp_path, cfg), stage])

    assert runlog.last_by_stage(cfg)[stage]["ok"] is ok


def test_a_scrubber_change_reaches_diary_and_judge_text(tmp_path):
    cfg = _cfg(tmp_path)
    old = f"used api_key={SECRET} here"
    with closing(connect(cfg)) as con:
        pipeline.ensure_schema(con)
        con.execute("CREATE TABLE IF NOT EXISTS pattern_summaries (pattern_id TEXT PRIMARY KEY, summary TEXT, "
                    "model TEXT, updated_at TIMESTAMPTZ)")
        con.execute("INSERT INTO diary (sid, day, summary) VALUES ('s', '2026-12-01', ?)", [json.dumps({"did": old})])
        con.execute("INSERT INTO incidents (flag_id, judge, prompt_version, root_cause) VALUES ('f', 'j', 'p', ?)", [old])
        con.execute("INSERT INTO judge_failures VALUES ('g', 'j', 'p', 1, ?, now())", [old])
        con.execute("INSERT INTO pattern_summaries VALUES ('x', ?, 'm', now())", [old])

    assert ingest(cfg)["errors"] == 0

    with closing(connect(cfg)) as con:
        for table, column in (("diary", "summary"), ("incidents", "root_cause"),
                              ("judge_failures", "last_error"), ("pattern_summaries", "summary")):
            value, = con.execute(f"SELECT {column} FROM {table}").fetchone()
            assert SECRET not in value and "here" in value, table
