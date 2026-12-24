import subprocess
from dataclasses import replace

import pytest

from agent_lore.config import Config
from agent_lore.remote import parse, send, why_unavailable

_WORDS = ["é", "'q'", "$(rm x)", '"z"']


@pytest.fixture
def cfg(tmp_path):
    return Config(machine="mac", data_dir=tmp_path, dev_roots=[],
                  archive_host="archive-host", host_repo="D:/dev/agent-lore")


def test_words_travel_on_stdin_not_the_command_line(cfg, capsys):
    seen = {}

    def fake_run(cmd, input=None, **kwargs):
        seen["cmd"] = cmd
        seen["input"] = input
        return subprocess.CompletedProcess(cmd, 0, stdout="found é\n".encode(), stderr=b"")

    assert send(cfg, "find", _WORDS, run=fake_run) == 0
    assert seen["cmd"][:6] == ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "archive-host"]
    for word in _WORDS:
        assert all(word not in arg for arg in seen["cmd"])
    assert seen["input"].isascii()
    assert parse(seen["input"].decode()) == ["find", *_WORDS]
    script = seen["cmd"][-1]
    assert "$env:PYTHONUTF8='1'" in script
    assert "[Console]::OutputEncoding" in script
    assert "Set-Location -LiteralPath 'D:/dev/agent-lore'" in script
    assert "(Get-Command uv -ErrorAction SilentlyContinue).Source" in script
    assert r"Join-Path $env:APPDATA 'Python\Python314\Scripts\uv.exe'" in script
    assert "& $uv run --frozen --quiet agent-lore remote" in script
    assert "exit $LASTEXITCODE" in script
    captured = capsys.readouterr()
    assert captured.out == "found é\n"
    assert captured.err == ""


def test_parse_refuses_other_commands():
    with pytest.raises(ValueError):
        parse('{"command": "ingest", "args": []}')
    with pytest.raises(ValueError):
        parse('{"command": "find", "args": "word"}')
    with pytest.raises(ValueError):
        parse('{"command": "day", "args": ["2026-12-20", 1]}')
    assert parse('{"command": "day", "args": ["2026-12-20"]}') == ["day", "2026-12-20"]
    assert parse('{"command": "find", "args": []}') == ["find"]


def test_unavailable_reasons(cfg):
    assert why_unavailable(cfg) is None
    inbox = why_unavailable(replace(cfg, archive_host="inbox"))
    assert inbox == "Remote search is unavailable: this machine uses the drop box, not the archive host."
    missing = why_unavailable(replace(cfg, host_repo=""))
    assert missing == "Remote search is unavailable: host_repo is not set."


def test_unreachable_host_says_so(cfg, capsys):
    def fake_run(cmd, input=None, **kwargs):
        return subprocess.CompletedProcess(cmd, 255, stdout=b"", stderr=b"ssh failed")

    assert send(cfg, "day", ["2026-12-20"], run=fake_run) == 255
    captured = capsys.readouterr()
    assert captured.err == "The archive host is off or unreachable.\n"
    assert captured.out == ""
    assert "ssh failed" not in captured.err


def test_bad_host_repo_refused(cfg):
    def refuse(run_cfg):
        def fake_run(*args, **kwargs):
            raise AssertionError("ssh should not run")

        with pytest.raises(ValueError):
            send(run_cfg, "find", ["x"], run=fake_run)

    for host_repo in ("D:/dev/agent-lore; calc", "D:/dev/$(rm)", "D:/dev/agent-lore'", ""):
        refuse(replace(cfg, host_repo=host_repo))
    refuse(replace(cfg, archive_host="-archive-host"))

    seen = {}

    def ok_run(cmd, input=None, **kwargs):
        seen["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")

    assert send(replace(cfg, host_repo="D:/dev/agent lore"), "find", ["zephyr"], run=ok_run) == 0
    assert "Set-Location -LiteralPath 'D:/dev/agent lore'" in seen["cmd"][-1]
    assert "zephyr" not in seen["cmd"][-1]


def test_a_failure_on_the_host_is_shown(cfg, capsys):
    def fake_run(cmd, input=None, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, stdout=b"", stderr="No search index yet é\n".encode())

    assert send(cfg, "find", ["x"], run=fake_run) == 1
    assert capsys.readouterr().err == "No search index yet é\n"
