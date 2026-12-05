from pathlib import Path
from agent_lore.config import Config
from agent_lore.collect import collect
from agent_lore.sources import SourceDef
from agent_lore.ingest import ingest
from agent_lore.db import connect
FX = Path(__file__).parent / "fixtures"
def setup_db(tmp_path):
    home = tmp_path / "home"; d = home / ".claude/projects/-Users-user-Dev-ProjectA"; d.mkdir(parents=True)
    (d / "S1.jsonl").write_text((FX / "claude_code/basic.jsonl").read_text().replace("Fix the bug in foo.py", "Fix foo.py ghp_" + "x" * 36))
    cfg = Config(machine="laptop", data_dir=tmp_path / "data", dev_roots=["/Users/user/Dev"])
    src = SourceDef("claude_code", {p: ["~/.claude/projects"] for p in ("darwin", "linux", "win32")}, ["**/*.jsonl"])
    collect(cfg, [src], home=home)
    return cfg
def test_ingest_idempotent_and_scrubbed(tmp_path):
    cfg = setup_db(tmp_path); r1 = ingest(cfg); r2 = ingest(cfg)
    assert r1["sessions"] == 1 and r2["skipped"] == 1 and r2["sessions"] == 0
    con = connect(cfg)
    assert con.execute("select project, n_turns from sessions").fetchone() == ("ProjectA", 13)
    assert con.execute("select user_kind from turns where role = 'user' order by seq").fetchall() == [("human",), ("human",), ("injected",), ("human",), ("human",), ("human",)]
    assert con.execute("select count(*) from tool_calls where is_error").fetchone()[0] == 1
    assert "ghp_" not in con.execute("select string_agg(text, ' ') from turns").fetchone()[0]


def test_exclude_cwds_drops_and_restores_without_reparse(tmp_path):
    from dataclasses import replace
    cfg = setup_db(tmp_path)
    assert ingest(cfg)["sessions"] == 1
    cwd = connect(cfg).execute("select cwd from sessions").fetchone()[0]
    out = replace(cfg, exclude_cwds=(cwd.upper().replace("/", "\\") + "*",))  # case and separators don't matter
    assert ingest(out)["excluded"] == 1
    con = connect(cfg)
    assert con.execute("select count(*) from sessions").fetchone()[0] == 0
    assert con.execute("select count(*) from turns").fetchone()[0] == 0
    con.close()
    assert ingest(out)["excluded"] == 1  # stays out, no work
    back = ingest(cfg)
    assert back["sessions"] == 1 and back["excluded"] == 0
    assert ingest(cfg)["skipped"] == 1


def _manifest(machine, week, head="a" * 40):
    return {"schema": 1, "machine": machine, "iso_week": week, "collected_at": "2026-11-10T01:02:03+00:00",
            "os": {"system": "Darwin", "release": "25.0", "machine": "arm64"},
            "agents": {"claude": "2.5.1", "codex": None},
            "repos": [{"path": "/dev/alpha", "head": head, "branch": "main", "dirty": False, "role": None}],
            "files": [{"path": "~/.claude/settings.json", "present": True, "sha256": "b" * 64, "size": 2, "mtime_ns": 5},
                      {"path": "~/.codex/config.toml", "present": False}]}


def test_ingest_loads_context_snapshots_idempotently(tmp_path):
    import json
    cfg = Config(machine="laptop", data_dir=tmp_path / "data", dev_roots=[])
    d = cfg.data_dir / "raw/laptop/_context"; d.mkdir(parents=True)
    other = cfg.data_dir / "raw/archive-host/_context"; other.mkdir(parents=True)
    (d / "2026-W45.json").write_text(json.dumps(_manifest("laptop", "2026-W45")))
    (other / "2026-W45.json").write_text(json.dumps(_manifest("archive-host", "2026-W45")))
    from agent_lore.collect import open_state
    con = open_state(cfg)
    for machine, p in (("laptop", d), ("archive-host", other)):
        con.execute("INSERT INTO collected VALUES (?, '_context', '2026-W45.json', 1, 1, 'x', ?, now(), now(), '2026-W45')",
                    [machine, str(p / "2026-W45.json")])
    con.close()
    r1 = ingest(cfg); r2 = ingest(cfg)
    assert r1["context_snapshots"] == 2 and r2["context_snapshots"] == 0 and r1["errors"] == 0
    db = connect(cfg)
    rows = db.execute("select machine, iso_week, n_repos, n_files, n_present from context_snapshots").fetchall()
    assert sorted(rows) == sorted([("laptop", "2026-W45", 1, 2, 1), ("archive-host", "2026-W45", 1, 2, 1)])
    # changed manifest replaces the row, never duplicates it
    (d / "2026-W45.json").write_text(json.dumps(_manifest("laptop", "2026-W45", head="c" * 40)))
    assert ingest(cfg)["context_snapshots"] == 1
    assert db.execute("select count(*) from context_snapshots").fetchone()[0] == 2
    assert db.execute("select manifest from context_snapshots where machine='laptop'").fetchone()[0].count("c" * 40) == 1
    assert db.execute("select count(*) from sessions").fetchone()[0] == 0  # not treated as an agent
