"""Command Code: one JSONL file per session, Claude-style content blocks, synthetic records only."""
import json

from agent_lore.collect import collect
from agent_lore.config import Config
from agent_lore.db import connect
from agent_lore.ingest import ingest
from agent_lore.parsers import PARSERS, native_id, session_file
from agent_lore.sources import SOURCES


def _msg(n, role, content, source=None, **extra):
    meta = {"messageId": f"m{n}"} | ({"source": source} if source else {})
    return {"type": "message", "id": f"r{n}", "parentId": f"r{n - 1}", "timestamp": f"2026-12-01T10:00:{n:02d}.000Z",
            "message": {"role": role, "content": content, "meta": meta}, **extra}


def _use(cid, name, **inp):
    return {"type": "tool_use", "id": cid, "name": name, "input": inp}


def _result(cid, text):
    return {"type": "tool_result", "tool_use_id": cid, "content": [{"type": "text", "text": text}]}


RECORDS = [
    {"type": "session", "id": "abc", "version": 3, "cwd": "/synthetic/demo", "timestamp": "2026-12-01T10:00:00.000Z"},
    {"type": "session_info", "id": "i", "parentId": None, "name": "demo", "timestamp": "2026-12-01T10:00:00.000Z"},
    _msg(1, "user", [{"type": "text", "text": "fix the test"}], source="user"),
    _msg(2, "assistant", [{"type": "thinking", "thinking": "look first", "signature": "s"},
                          {"type": "text", "text": "Reading."},
                          _use("a", "read_file", file_path="/synthetic/demo/x.py"),
                          _use("b", "shell_command", command="pytest -q"),
                          _use("c", "read_directory", path="/synthetic/demo"),
                          _use("d", "agent", description="look around", prompt="p")],
         model="test/model", usage={"inputTokens": 10, "outputTokens": 5, "cacheReadTokens": 3}),
    _msg(3, "user", [_result("a", "Error handling lives here"), _result("b", "Exit code: 1\n1 failed"),
                     _result("c", "Error: Tool \"read_directory\" requires permission"),
                     _result("d", "Command timed out after 10s")], source="tool"),
    _msg(4, "user", [{"type": "text", "text": "<system-reminder>be brief</system-reminder>"}], source="user"),
]


def _write(root, records=RECORDS):
    path = root / ".commandcode" / "projects" / "users-x-dev-demo" / "abc.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def test_parses_turns_tools_and_failures(tmp_path):
    result = PARSERS["commandcode"](_write(tmp_path))

    assert (result.session_id, result.agent, result.cwd) == ("abc", "commandcode", "/synthetic/demo")
    assert [(t.role, t.user_kind) for t in result.turns] == [("user", "human"), ("assistant", None),
                                                             ("user", "injected")]
    first, reply = result.turns[0], result.turns[1]
    assert first.text == "fix the test"
    assert (reply.text, reply.reasoning, reply.model) == ("Reading.", "look first", "test/model")
    assert (reply.tokens_in, reply.tokens_out, reply.tokens_cache) == (10, 5, 3)
    assert [(c.tool_name, c.tool_class, c.is_error) for c in result.tool_calls] == [
        ("read_file", "read", False), ("shell_command", "shell", True), ("read_directory", "search", True),
        ("agent", "subagent", True)]
    assert result.tool_calls[1].error_text == "Exit code: 1\n1 failed"
    assert result.tool_calls[1].key_arg == "pytest -q"
    assert result.bad_lines == 0


def test_only_session_files_are_sessions(tmp_path):
    path = _write(tmp_path)

    assert session_file("commandcode", path) and native_id("commandcode", path) == "abc"
    assert not session_file("commandcode", path.with_name("abc.checkpoints.jsonl"))
    assert not session_file("commandcode", tmp_path / ".commandcode" / "history.jsonl")


def test_collected_sessions_reach_the_database(tmp_path):
    path = _write(tmp_path / "home")
    path.with_name("abc.checkpoints.jsonl").write_text('{"id":"k","prompt":"fix the test"}\n', encoding="utf-8")
    (tmp_path / "home" / ".commandcode" / "history.jsonl").write_text('{"text":"fix"}\n', encoding="utf-8")
    cfg = Config(machine="host", data_dir=tmp_path / "data", dev_roots=[])
    collect(cfg, SOURCES, home=tmp_path / "home")

    counts = ingest(cfg)

    assert (counts["errors"], counts["sessions"], counts["tool_calls"]) == (0, 1, 4)
    with closing_con(cfg) as con:
        assert con.execute("SELECT agent, cwd FROM sessions").fetchall() == [("commandcode", "/synthetic/demo")]


def closing_con(cfg):
    from contextlib import closing
    return closing(connect(cfg))


def test_a_blocked_command_is_flagged_as_a_denial(tmp_path):
    from agent_lore.detect import run_rules

    denied = 'Error: Tool "write_file" requires permissions. Use --yolo to enable file writes'
    _write(tmp_path / "home", [
        RECORDS[0],
        _msg(2, "assistant", [_use("w", "write_file", file_path="/synthetic/demo/y.py", content="x")]),
        _msg(3, "user", [_result("w", denied)], source="tool"),
    ])
    cfg = Config(machine="host", data_dir=tmp_path / "data", dev_roots=[])
    collect(cfg, SOURCES, home=tmp_path / "home")
    ingest(cfg)

    assert run_rules(cfg)["permission_denied"] == 1
