import json

from agent_lore import modelload
from agent_lore.config import load


def _fake(loaded, calls):
    def lms(*args):
        calls.append(args)
        return json.dumps([{"identifier": m} for m in loaded]) if args[0] == "ps" else ""
    return lms


def test_ensure_loaded_loads_only_when_missing():
    calls = []
    assert modelload.ensure_loaded("m", _fake(["m"], calls)) is True
    assert [c[0] for c in calls] == ["ps"]
    calls.clear()
    assert modelload.ensure_loaded("m", _fake([], calls)) is False
    assert calls[1][:4] == ("load", "m", "-c", "24576")


def test_diary_settings(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('machine = "h"\njudge_model = "q+nothink"\n')
    cfg = load(p)
    assert (cfg.diary_enabled, cfg.diary_model_name, cfg.host_repo, cfg.quiet_status_url) == (False, "q", "", "")
    p.write_text('machine = "h"\ndiary_enabled = true\ndiary_model = "d"\nhost_repo = "D:/x"\nquiet_status_url = "http://h/s/status"\n')
    cfg = load(p)
    assert (cfg.diary_enabled, cfg.diary_model_name, cfg.host_repo) == (True, "d", "D:/x")
