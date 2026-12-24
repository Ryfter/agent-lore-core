import io
import json
import sys
from datetime import date
from pathlib import Path

import pytest

from agent_lore.cli import main
from agent_lore.config import Config, load as load_config
from tests.diary_seed import seed


def _config(tmp_path, **fields):
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    lines = ['machine = "host"', f'data_dir = "{data.as_posix()}"', "dev_roots = []"]
    for key, value in fields.items():
        if isinstance(value, bool):
            lines.append(f"{key} = {'true' if value else 'false'}")
        else:
            lines.append(f'{key} = "{value}"')
    path = tmp_path / "config.toml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path, data


def _cfg(data):
    return Config(machine="host", data_dir=data, dev_roots=[])


def _guard(monkeypatch, conf):
    """Fail if main() loads the real default config. Remote has to keep the --config it was given."""
    def load_guard(path=None):
        assert path is not None and Path(path) == conf, "main() ran without the --config it was given"
        return load_config(path)

    monkeypatch.setattr("agent_lore.cli.load", load_guard)


def _commands(data):
    log = data / "state" / "runs.jsonl"
    if not log.is_file():
        return []
    return [json.loads(line)["command"] for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_index_then_find_prints_a_hit_and_logs_only_index(tmp_path, monkeypatch, capsys):
    conf, data = _config(tmp_path)
    _guard(monkeypatch, conf)
    seed(_cfg(data), "s1", [("2026-12-20T17:00:00Z", "user", "see the zephyrcoil"),
                            ("2026-12-20T17:05:00Z", "assistant", "done")])
    main(["--config", str(conf), "index"])
    capsys.readouterr()
    main(["--config", str(conf), "find", "zephyrcoil"])
    out = capsys.readouterr().out
    assert "zephyrcoil" in out and "session s1" in out
    assert _commands(data) == ["index"]


def test_find_limit_treats_a_dash_word_as_a_word(tmp_path, monkeypatch, capsys):
    conf, data = _config(tmp_path)
    _guard(monkeypatch, conf)
    seed(_cfg(data), "newer", [("2026-12-20T19:00:00Z", "user", "ordinary afternoon")])
    seed(_cfg(data), "older", [("2026-12-20T17:00:00Z", "user", "pass -x through")])
    main(["--config", str(conf), "index"])
    capsys.readouterr()
    main(["--config", str(conf), "find", "--limit", "1", "--", "-x"])
    out = capsys.readouterr().out
    assert "-x" in out and "session older" in out
    assert "ordinary" not in out and "newer" not in out


def test_find_on_a_producer_forwards_flags_then_words(tmp_path, monkeypatch):
    conf, _data = _config(tmp_path, archive_host="archive-host", host_repo="D:/dev/agent-lore")
    _guard(monkeypatch, conf)
    calls = []

    def fake_send(cfg, command, args, run=None):
        calls.append((command, list(args)))
        return 0

    monkeypatch.setattr("agent_lore.remote.send", fake_send)
    main(["--config", str(conf), "find", "word"])
    main(["--config", str(conf), "find", "--since", "2026-12-01", "--project", "lore", "--limit", "3",
          "alpha", "beta"])
    main(["--config", str(conf), "find", "--show", "abc"])
    main(["--config", str(conf), "day", "2026-12-20"])
    assert calls == [
        ("find", ["--limit", "10", "--", "word"]),
        ("find", ["--since", "2026-12-01", "--project", "lore", "--limit", "3", "--", "alpha", "beta"]),
        ("find", ["--limit", "10", "--show", "abc", "--"]),
        ("day", ["--", "2026-12-20"]),
    ]


def test_producer_search_says_why_and_keeps_the_hosts_exit_code(tmp_path, monkeypatch, capsys):
    conf, _data = _config(tmp_path, archive_host="inbox")
    _guard(monkeypatch, conf)

    def fake_send(*_args, **_kwargs):
        raise AssertionError("send should not run when remote search is unavailable")

    monkeypatch.setattr("agent_lore.remote.send", fake_send)
    with pytest.raises(SystemExit) as exc:
        main(["--config", str(conf), "find", "word"])
    assert exc.value.code == 1
    assert capsys.readouterr().out == (
        "Remote search is unavailable: this machine uses the drop box, not the archive host.\n")

    conf, _data = _config(tmp_path, archive_host="archive-host", host_repo="D:/dev/agent-lore")
    _guard(monkeypatch, conf)

    def fake_send_fail(cfg, command, args, run=None):
        return 9

    monkeypatch.setattr("agent_lore.remote.send", fake_send_fail)
    with pytest.raises(SystemExit) as exc:
        main(["--config", str(conf), "day", "2026-12-20"])
    assert exc.value.code == 9


def test_remote_keeps_config_and_prints_the_hit(tmp_path, monkeypatch, capsys):
    conf, data = _config(tmp_path)
    _guard(monkeypatch, conf)
    seed(_cfg(data), "s1", [("2026-12-20T17:00:00Z", "user", "see the zephyrcoil"),
                            ("2026-12-20T17:05:00Z", "assistant", "done")])
    main(["--config", str(conf), "index"])
    capsys.readouterr()
    monkeypatch.setattr(sys, "stdin", io.StringIO('{"command": "find", "args": ["--", "zephyrcoil"]}'))
    main(["--config", str(conf), "remote"])
    out = capsys.readouterr().out
    assert "zephyrcoil" in out and "session s1" in out
    assert _commands(data) == ["index"]


def test_find_needs_words_or_show(tmp_path, monkeypatch, capsys):
    conf, data = _config(tmp_path)
    _guard(monkeypatch, conf)
    seed(_cfg(data), "s1", [("2026-12-20T17:00:00Z", "user", "see the zephyrcoil")])
    main(["--config", str(conf), "index"])
    capsys.readouterr()
    main(["--config", str(conf), "find", "--show", "s1"])
    assert "zephyrcoil" in capsys.readouterr().out
    with pytest.raises(SystemExit) as exc:
        main(["--config", str(conf), "find"])
    assert exc.value.code == 2
    assert "words or --show" in capsys.readouterr().err


def test_day_prints_the_diary_file_and_is_not_logged(tmp_path, monkeypatch, capsys):
    conf, data = _config(tmp_path)
    _guard(monkeypatch, conf)
    folder = data / "diary"
    folder.mkdir()
    (folder / "2026-12-20.md").write_text("café day\n", encoding="utf-8")
    seen = []

    def spy(**kwargs):
        seen.append(kwargs.get("encoding"))

    monkeypatch.setattr(sys.stdout, "reconfigure", spy, raising=False)
    main(["--config", str(conf), "day", "2026-12-20"])
    assert capsys.readouterr().out == "café day\n"
    assert seen == ["utf-8"]
    assert _commands(data) == []


def test_find_reconfigures_stdout_to_utf8(tmp_path, monkeypatch, capsys):
    conf, data = _config(tmp_path)
    _guard(monkeypatch, conf)
    seed(_cfg(data), "s1", [("2026-12-20T17:00:00Z", "user", "café session")])
    main(["--config", str(conf), "index"])
    capsys.readouterr()
    seen = []
    monkeypatch.setattr(sys.stdout, "reconfigure", lambda **kwargs: seen.append(kwargs.get("encoding")),
                        raising=False)
    main(["--config", str(conf), "find", "café"])
    assert "café" in capsys.readouterr().out
    assert seen == ["utf-8"]


def test_diary_exits_75_when_unloaded(tmp_path, monkeypatch, capsys):
    conf, _data = _config(tmp_path, diary_model="m")
    _guard(monkeypatch, conf)

    def fake_run(*_args, **_kwargs):
        return {"written": 0, "failed": 0, "one_shot": 0, "pending": 2, "days": 0, "unloaded": True}

    monkeypatch.setattr("agent_lore.diary.run", fake_run)
    with pytest.raises(SystemExit) as exc:
        main(["--config", str(conf), "diary"])
    assert exc.value.code == 75
    assert json.loads(capsys.readouterr().out)["unloaded"] is True


def test_diary_forwards_since_scheduled_and_redo(tmp_path, monkeypatch, capsys):
    conf, _data = _config(tmp_path, diary_model="m")
    _guard(monkeypatch, conf)
    seen = {}

    def fake_run(cfg, since=None, scheduled=False, *, redo=False, **_kwargs):
        seen["since"] = since
        seen["scheduled"] = scheduled
        seen["redo"] = redo
        return {"written": 1, "failed": 0, "one_shot": 0, "pending": 0, "days": 1}

    monkeypatch.setattr("agent_lore.diary.run", fake_run)
    main(["--config", str(conf), "diary", "--since", "2026-12-01", "--scheduled", "--redo"])
    assert seen == {"since": date(2026, 12, 1), "scheduled": True, "redo": True}
    assert json.loads(capsys.readouterr().out)["written"] == 1
    assert _commands(tmp_path / "data") == ["diary"]


@pytest.mark.parametrize("since", ["yesterday", "2026-9-1"])
def test_find_refuses_a_since_that_is_not_a_date(tmp_path, monkeypatch, capsys, since):
    # Compared as text, either would silently hide matches and read as "no match".
    conf, _data = _config(tmp_path)
    _guard(monkeypatch, conf)
    with pytest.raises(SystemExit) as exc:
        main(["--config", str(conf), "find", "--since", since, "word"])
    assert exc.value.code == 2
    assert "--since" in capsys.readouterr().err


def test_a_value_that_starts_with_a_dash_is_forwarded_attached(tmp_path, monkeypatch):
    conf, _data = _config(tmp_path, archive_host="archive-host", host_repo="D:/dev/agent-lore")
    _guard(monkeypatch, conf)
    calls = []
    monkeypatch.setattr("agent_lore.remote.send", lambda cfg, command, args, run=None: calls.append(args) or 0)
    main(["--config", str(conf), "find", "--project=-scratch", "word"])
    assert calls == [["--project=-scratch", "--limit", "10", "--", "word"]]
