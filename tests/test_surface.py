import json
from datetime import datetime, timedelta, timezone

from agent_lore import patterns, proposals, surface
from agent_lore.cli import main
from agent_lore.config import Config
from agent_lore.db import connect
from agent_lore.judge.pipeline import PROMPT_VERSION, ensure_schema

NOW = datetime(2026, 10, 12, 12, tzinfo=timezone.utc)
TOKEN = "ghp_" + "a" * 36


def _cfg(tmp_path):
    return Config(machine="archive-host", data_dir=tmp_path, dev_roots=[], judge_model="m")


def _seed(cfg, error="BLOCKED - do not do that"):
    con = connect(cfg)
    ensure_schema(con)
    for n, sid in enumerate(("s1", "s2")):
        ended = (NOW - timedelta(days=n + 1)).isoformat()
        con.execute("INSERT INTO sessions (sid, agent, machine, project, ended_at) "
                    "VALUES (?, 'claude_code', 'laptop', 'alpha', ?)", [sid, ended])
        con.execute("INSERT INTO turns (sid, seq, role, text, model) VALUES (?, 3, 'assistant', 'raw words', 'model-x')", [sid])
        flag = f"f{n}"
        con.execute("INSERT INTO flags VALUES (?, 'permission_denied', ?, 3, 3, 2, '{}', ?)", [flag, sid, NOW])
        con.execute("INSERT INTO tool_calls (sid, call_id, turn_seq, seq, tool_name, tool_class, is_error, error_text) "
                    "VALUES (?, ?, 3, 0, 'Bash', 'shell', true, ?)", [sid, flag, error])
        con.execute("INSERT INTO incidents (flag_id, judge, prompt_version, confirmed_p, category, cost, confirmed) "
                    "VALUES (?, 'm', ?, 0.9, 'ignored-rule', 2, true)", [flag, PROMPT_VERSION])
    con.close()
    patterns.build(cfg, NOW)
    con = connect(cfg)
    pid = con.execute("SELECT pattern_id FROM patterns").fetchone()[0]
    con.close()
    return pid


def _fix(cfg, pid, **over):
    fix = {"id": "abc123", "pattern_id": pid, "created_at": NOW.isoformat(), "status": "pending", "reason": "",
           "kind": "rule", "title": "Stop doing that", "text": "Do the other thing.", "rationale": "It fails.",
           "target": {"repo": "alpha", "path": "AGENTS.md", "scope": "project", "agents": ["claude_code"]},
           "evidence": {"examples": [{"sid": "s1", "turn_from": 3, "turn_to": 3}]}, "model": "drafter"}
    fix.update(over)
    proposals.save(cfg, fix)
    return fix


def _head(path):
    """The front matter as a dict; every value is written as JSON, which YAML also reads."""
    _, block, body = path.read_text(encoding="utf-8").split("---\n", 2)
    return {k: json.loads(v) for k, v in (line.split(": ", 1) for line in block.splitlines())}, body


def test_writes_a_note_per_pattern_and_fix_with_provenance_and_restricted_label(tmp_path):
    cfg = _cfg(tmp_path)
    pid = _seed(cfg)
    _fix(cfg, pid)
    result = surface.build(cfg, now=NOW)
    out = tmp_path / "surface"
    assert result["patterns"] == 1 and result["fixes"] == 1

    head, body = _head(out / "patterns" / f"{pid}.md")
    assert head["id"] == f"agent-lore:pattern:{pid}"
    assert head["restricted"] is True and head["data_class"] == "personal"
    assert head["agents"] == ["claude_code"] and head["machines"] == ["laptop"] and head["models"] == ["model-x"]
    assert head["projects"] == ["alpha"]
    assert "s1 turns 3-3" in body and "raw words" not in body  # a pointer to the source, never the transcript

    head, body = _head(out / "fixes" / "abc123.md")
    assert head["status"] == "pending" and head["pattern"] == f"agent-lore:pattern:{pid}"
    assert "Not approved" in body

    index = json.loads((out / "index.json").read_text(encoding="utf-8"))
    assert [i["path"] for i in index["items"]] == ["fixes/abc123.md", f"patterns/{pid}.md"]
    start = (out / "index.md").read_text(encoding="utf-8")
    assert "Waiting for your review" in start and "fixes/abc123.md" in start


def test_secrets_and_terminal_escapes_never_leave(tmp_path):
    cfg = _cfg(tmp_path)
    pid = _seed(cfg)
    _fix(cfg, pid, title=f"Use {TOKEN}", text=f"export API_TOKEN={TOKEN}\x1b[2J", rationale=TOKEN)
    surface.build(cfg, now=NOW)
    written = "".join(p.read_text(encoding="utf-8") for p in (tmp_path / "surface").rglob("*") if p.is_file())
    assert TOKEN not in written and "\x1b" not in written


def test_a_rerun_removes_only_its_own_stale_notes(tmp_path):
    cfg = _cfg(tmp_path)
    pid = _seed(cfg)
    fix = _fix(cfg, pid)
    surface.build(cfg, now=NOW)
    mine = tmp_path / "surface" / "patterns" / "my-note.md"
    mine.write_text("keep me", encoding="utf-8")
    (proposals.proposals_dir(cfg) / f"{fix['id']}.json").unlink()
    surface.build(cfg, now=NOW)
    assert not (tmp_path / "surface" / "fixes" / "abc123.md").exists()
    assert mine.read_text(encoding="utf-8") == "keep me"


def test_a_machine_without_pattern_data_keeps_the_pattern_notes(tmp_path):
    cfg = _cfg(tmp_path)
    pid = _seed(cfg)
    surface.build(cfg, now=NOW)
    con = connect(cfg)
    con.execute("DROP TABLE patterns")
    con.close()
    surface.build(cfg, now=NOW)
    out = tmp_path / "surface"
    assert (out / "patterns" / f"{pid}.md").exists()
    assert any(i["path"] == f"patterns/{pid}.md" for i in json.loads((out / "index.json").read_text())["items"])


def test_cli_writes_to_the_chosen_folder(tmp_path, capsys):
    cfg = _cfg(tmp_path)
    _seed(cfg)
    config = tmp_path / "config.toml"
    config.write_text(f'machine = "archive-host"\ndata_dir = "{tmp_path.as_posix()}"\njudge_model = "m"\n', encoding="utf-8")
    main(["--config", str(config), "surface", "--out", str(tmp_path / "elsewhere")])
    assert json.loads(capsys.readouterr().out)["patterns"] == 1
    assert (tmp_path / "elsewhere" / "index.md").exists()
