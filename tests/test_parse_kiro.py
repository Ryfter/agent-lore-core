import json
from pathlib import Path

from agent_lore.parsers import companions, native_id, session_file
from agent_lore.parsers.kiro import parse_kiro

FX = Path(__file__).parent / "fixtures/kiro/sessions/cli/sess-a.jsonl"


def test_parse_kiro_session():
    result = parse_kiro(FX)
    assert (result.session_id, result.cwd) == ("sess-a", "/Users/dev/proj/demo")
    assert (result.started_at, result.ended_at) == (
        "2026-09-04T03:00:00.000000Z",
        "2026-09-04T03:04:00.000000Z",
    )
    assert [turn.role for turn in result.turns] == ["user", "assistant"]
    assert [turn.user_kind for turn in result.turns] == ["human", None]
    assert result.turns[0].text == "Add a counter."
    assert result.turns[0].ts == "2025-09-04T04:00:00Z"
    assert result.turns[1].ts is None
    assert result.turns[1].text == "Reading it."
    assert result.turns[1].reasoning == "Look at main.py"
    assert result.turns[1].is_subagent is False
    read, shell = result.tool_calls
    assert (read.tool_name, read.tool_class, read.key_arg, read.is_error, read.result_text, read.turn_seq) == (
        "read",
        "read",
        "/Users/dev/proj/demo/main.py",
        False,
        "print(1)",
        1,
    )
    assert (shell.tool_name, shell.tool_class, shell.key_arg, shell.is_error, shell.error_text) == (
        "shell",
        "shell",
        "pytest -q",
        True,
        "1 failed",
    )
    assert result.bad_lines == 1


def test_kiro_entry_is_nonempty_cli_jsonl():
    assert session_file("kiro", FX) is True
    assert native_id("kiro", FX) == "sess-a"
    assert [path.name for path in companions("kiro", FX)] == ["sess-a.json"]
    empty = FX.with_name("sess-empty.jsonl")
    assert empty.stat().st_size == 0
    assert session_file("kiro", empty) is False
    assert session_file("kiro", FX.with_suffix(".json")) is False
    other = FX.parents[2] / "session-index" / "index.jsonl"
    assert session_file("kiro", other) is False


def test_subagent_user_turns_are_agent_and_dict_results(tmp_path):
    folder = tmp_path / "sessions" / "cli"
    folder.mkdir(parents=True)
    (folder / "sub-1.json").write_text(
        json.dumps(
            {
                "session_id": "sub-1",
                "cwd": "/Users/dev/proj/demo",
                "created_at": "2026-09-04T04:00:00Z",
                "updated_at": "2026-09-04T04:01:00Z",
                "session_created_reason": "subagent",
            }
        )
    )
    rows = [
        {
            "version": "v1",
            "kind": "Prompt",
            "data": {"message_id": "p1", "content": [{"kind": "text", "data": "Check the tests."}]},
        },
        {
            "version": "v1",
            "kind": "AssistantMessage",
            "data": {
                "message_id": "a1",
                "content": [
                    {
                        "kind": "toolUse",
                        "data": {
                            "toolUseId": "use-9",
                            "name": "shell",
                            "input": {"command": "pytest -q", "working_dir": "/Users/dev/proj/demo"},
                        },
                    }
                ],
            },
        },
        {
            "version": "v1",
            "kind": "ToolResults",
            "data": {
                "message_id": "r1",
                "content": [
                    {
                        "kind": "toolResult",
                        "data": {
                            "toolUseId": "use-9",
                            "status": "success",
                            "content": [{"kind": "text", "data": {"exit_status": "ok", "stdout": "1 passed", "stderr": ""}}],
                        },
                    }
                ],
            },
        },
        {
            "version": "v1",
            "kind": "Prompt",
            "data": {"message_id": "p2", "content": [{"kind": "text", "data": "Thanks."}]},
        },
    ]
    path = folder / "sub-1.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = parse_kiro(path)
    assert [turn.user_kind for turn in result.turns if turn.role == "user"] == ["agent", "agent"]
    assert all(turn.is_subagent for turn in result.turns)
    assert result.tool_calls[0].is_error is False
    assert '"stdout": "1 passed"' in result.tool_calls[0].result_text
