import json
from pathlib import Path

import pytest

from agent_lore.parsers import native_id, session_file
from agent_lore.parsers.gemini import parse_gemini
from agent_lore.parsers.model import key_arg, tool_class

FX = Path(__file__).parent / "fixtures/gemini/brain/conv-1/.system_generated/logs/transcript_full.jsonl"


def test_parse_gemini_steps():
    result = parse_gemini(FX)
    assert result.session_id == "conv-1"
    assert result.cwd == "/Users/dev/proj/demo"
    assert [turn.role for turn in result.turns] == ["user", "system", "assistant", "assistant", "system"]
    assert result.turns[0].user_kind == "human"
    assert result.turns[0].text == "Add a counter.\n\nextra context"
    assert result.turns[0].ts == "2026-09-03T01:00:00Z"
    assert result.turns[1].text == "saved"
    assert result.turns[2].reasoning == "check the tree"
    assert result.turns[2].text == ""
    assert result.turns[3].text == "I will stop."
    assert result.turns[3].reasoning is None
    assert result.turns[4].text == "marker"
    found, viewed = result.tool_calls
    assert (found.tool_name, found.tool_class, found.key_arg, found.is_error, found.result_text, found.turn_seq) == (
        "find_by_name",
        "search",
        "*.py",
        False,
        "found app.py",
        2,
    )
    assert json.loads(found.input_json) == {"Pattern": "*.py", "SearchDirectory": "/Users/dev/proj/demo"}
    assert (viewed.tool_name, viewed.tool_class, viewed.key_arg, viewed.is_error, viewed.error_text) == (
        "view_file",
        "read",
        "/Users/dev/proj/demo/app.py",
        True,
        "missing",  # the step's "error" field, not its content
    )
    assert result.bad_lines == 1


def test_gemini_entry_is_transcript_full():
    assert session_file("gemini", FX) is True
    assert native_id("gemini", FX) == "conv-1"
    assert session_file("gemini", FX.with_name("transcript.jsonl")) is False


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("view_file", "read"),
        ("find_by_name", "search"),
        ("run_command", "shell"),
        ("grep_search", "search"),
        ("write_to_file", "edit"),
        ("search_web", "web"),
    ],
)
def test_gemini_tool_names_classify(name, expected):
    assert tool_class(name) == expected


def test_gemini_argument_names_prefer_the_command():
    assert key_arg("view_file", {"AbsolutePath": "/Users/dev/proj/demo/app.py"}) == "/Users/dev/proj/demo/app.py"
    assert key_arg("run_command", {"CommandLine": "pytest -q", "Cwd": "/Users/dev/proj/demo"}) == "pytest -q"
    assert key_arg("find_by_name", {"SearchDirectory": "/Users/dev/proj/demo"}) == "/Users/dev/proj/demo"


def test_orphan_generic_and_command_cwd(tmp_path):
    folder = tmp_path / "brain" / "conv-2" / ".system_generated" / "logs"
    folder.mkdir(parents=True)
    rows = [
        {
            "step_index": 0,
            "source": "MODEL",
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "created_at": "2026-09-03T02:00:00Z",
            "content": "Running.",
            "tool_calls": [
                {
                    "name": "run_command",
                    "args": {
                        "CommandLine": "pytest -q",
                        "Cwd": "/Users/dev/proj/demo",
                        "toolAction": "run",
                        "toolSummary": "tests",
                    },
                }
            ],
        },
        {"step_index": 1, "source": "MODEL", "type": "GENERIC", "status": "DONE", "content": "ok"},
        {"step_index": 2, "source": "MODEL", "type": "GENERIC", "status": "RUNNING", "content": "still going"},
    ]
    path = folder / "transcript_full.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = parse_gemini(path)
    assert result.cwd == "/Users/dev/proj/demo"
    assert result.tool_calls[0].tool_class == "shell"
    assert result.tool_calls[0].is_error is False
    assert "toolAction" not in result.tool_calls[0].input_json
    assert [turn.role for turn in result.turns] == ["assistant", "system"]
    assert result.turns[1].text == "still going"


def test_output_pairing_stops_at_next_planner_step(tmp_path):
    folder = tmp_path / "brain" / "conv-3" / ".system_generated" / "logs"
    folder.mkdir(parents=True)

    def planner(i, cmd):
        return {"step_index": i, "source": "MODEL", "type": "PLANNER_RESPONSE", "status": "DONE",
                "content": "", "tool_calls": [{"name": "run_command", "args": {"CommandLine": cmd}}]}

    rows = [
        planner(0, "first"),
        planner(1, "second"),
        {"step_index": 2, "source": "MODEL", "type": "GENERIC", "status": "ERROR", "content": "boom"},
    ]
    path = folder / "transcript_full.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = parse_gemini(path)
    first, second = result.tool_calls
    assert first.result_text is None and first.is_error is False
    assert second.result_text == "boom" and second.is_error is True


def test_error_text_is_geminis_error_field_not_the_timestamp_header(tmp_path):
    folder = tmp_path / "brain" / "conv-4" / ".system_generated" / "logs"
    folder.mkdir(parents=True)
    rows = [
        {"step_index": 0, "source": "MODEL", "type": "PLANNER_RESPONSE", "status": "DONE", "content": "",
         "tool_calls": [{"name": "view_file", "args": {"AbsolutePath": "/w/missing.go"}}]},
        {"step_index": 1, "source": "MODEL", "type": "GENERIC", "status": "ERROR",
         "error": "failed to read file: stat /w/missing.go: no such file or directory",
         "content": "Created At: 2026-10-17T10:32:35-06:00\nCompleted At: 2026-10-17T10:32:35-06:00\n"
                    "Encountered error in step execution: failed to read file: stat /w/missing.go: no such file"},
    ]
    path = folder / "transcript_full.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    call = parse_gemini(path).tool_calls[0]
    assert call.is_error and call.error_text.startswith("failed to read file")
