import json
from pathlib import Path

import pytest

from agent_lore.parsers import companions, native_id, session_file
from agent_lore.parsers.grok import parse_grok
from agent_lore.parsers.model import key_arg, tool_class

FX = Path(__file__).parent / "fixtures/grok/box/chat_history.jsonl"


def test_parse_grok_session():
    result = parse_grok(FX)
    assert (result.session_id, result.cwd, result.git_branch) == ("native-9", "/Users/dev/proj/demo", "feature")
    assert (result.started_at, result.ended_at) == ("2026-09-01T12:00:00.000000Z", "2026-09-01T12:05:00.000000Z")
    assert [turn.role for turn in result.turns] == ["system", "user", "user", "user", "assistant", "assistant"]
    assert [turn.user_kind for turn in result.turns] == [None, "injected", "injected", "human", None, None]
    assert result.turns[0].ts == "2026-09-01T12:00:00.000000Z"
    assert all(turn.ts is None for turn in result.turns[1:])
    assert result.turns[4].reasoning == "Look at helper.py"
    assert "cipher-text" not in (result.turns[4].reasoning or "")
    assert result.turns[4].text == "Reading it."
    assert result.turns[4].model == "grok-test"
    assert result.turns[5].reasoning == "Run the tests"
    read, shell = result.tool_calls
    assert (read.tool_name, read.tool_class, read.key_arg, read.is_error, read.result_text, read.turn_seq) == (
        "read_file",
        "read",
        "/Users/dev/proj/demo/helper.py",
        False,
        "def helper():\n    return 1\n",
        4,
    )
    assert (shell.tool_name, shell.tool_class, shell.key_arg, shell.is_error, shell.error_text) == (
        "run_terminal_command",
        "shell",
        "pytest -q",
        True,
        "1 failed",
    )
    assert result.bad_lines == 1
    assert result.turns[4].raw_json.startswith('{"type":"assistant"')


def test_grok_entry_file_is_chat_history_only():
    assert session_file("grok", FX) is True
    assert native_id("grok", FX) == "box"
    assert sorted(path.name for path in companions("grok", FX)) == ["events.jsonl", "summary.json"]
    log = FX.parent / "terminal" / "call1.log"
    assert session_file("grok", log) is False
    assert session_file("grok", FX.parent / "summary.json") is False


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("search_replace", "edit"),
        ("write", "edit"),
        ("run_terminal_command", "shell"),
        ("grep", "search"),
        ("web_fetch", "web"),
        ("spawn_subagent", "subagent"),
    ],
)
def test_grok_tool_names_classify(name, expected):
    assert tool_class(name) == expected


def test_grok_argument_names_are_keys():
    assert key_arg("read_file", {"target_file": "/Users/dev/proj/demo/helper.py", "limit": 10}) == (
        "/Users/dev/proj/demo/helper.py"
    )
    assert key_arg("list_dir", {"target_directory": "/Users/dev/proj/demo"}) == "/Users/dev/proj/demo"


def test_headless_dispatch_marks_user_turns_agent(tmp_path):
    folder = tmp_path / "dispatch"
    folder.mkdir()
    summary = {
        "info": {"id": "dispatch-1"},
        "created_at": "2026-09-02T00:00:00Z",
        "updated_at": "2026-09-02T00:01:00Z",
        "git_root_dir": "/Users/dev/proj/demo",
        "current_model_id": "grok-fallback",
    }
    (folder / "summary.json").write_text(json.dumps(summary))
    long = "e" * 5000
    rows = [
        {"type": "system", "content": "There is no human operator in this session."},
        {"type": "user", "content": [{"type": "text", "text": "<rules>\nbe brief\n</rules>"}]},
        {"type": "user", "content": [{"type": "text", "text": "Do the task."}]},
        {
            "type": "assistant",
            "content": "Ran it.",
            "tool_calls": [{"id": "call-9", "name": "write", "arguments": "{\"file_path\":\"/Users/dev/proj/demo/out.txt\"}"}],
        },
        {"type": "tool_result", "tool_call_id": "call-9", "content": long},
    ]
    (folder / "chat_history.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = parse_grok(folder / "chat_history.jsonl")
    assert result.cwd == "/Users/dev/proj/demo"
    assert [turn.user_kind for turn in result.turns if turn.role == "user"] == ["injected", "agent"]
    assert result.turns[3].model == "grok-fallback"
    assert result.tool_calls[0].tool_class == "edit"
    assert result.tool_calls[0].key_arg == "/Users/dev/proj/demo/out.txt"
    assert len(result.tool_calls[0].result_text) == 4000


def test_human_turn_strips_user_query_wrapper_and_counts_bad_event_lines(tmp_path):
    folder = tmp_path / "wrapped"
    folder.mkdir()
    (folder / "summary.json").write_text(json.dumps({"info": {"id": "wrapped-1"}}))
    rows = [
        {"type": "system", "content": "You are a coding agent."},
        {"type": "user", "content": [{"type": "text", "text": "<user_query>\nFix the build.\n</user_query>"}]},
        {"type": "user", "content": [{"type": "text", "text": "<user_query>no close tag"}]},
        {"type": "user", "content": [{"type": "text", "text": "<rules>\n<user_query>x</user_query>\n</rules>"}]},
    ]
    (folder / "chat_history.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (folder / "events.jsonl").write_text('{"type": "tool_completed", "outcome": "success"}\nnot json\n[1, 2]\n')
    result = parse_grok(folder / "chat_history.jsonl")
    users = [turn for turn in result.turns if turn.role == "user"]
    assert [turn.text for turn in users[:2]] == ["Fix the build.", "no close tag"]
    assert [turn.user_kind for turn in users] == ["human", "human", "injected"]
    assert users[2].text.startswith("<rules>")
    assert result.bad_lines == 2  # "not json" and the non-object row
