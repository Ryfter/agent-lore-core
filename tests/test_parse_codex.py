import json
from pathlib import Path
import pytest
from agent_lore.parsers.codex import parse_codex
FX = Path(__file__).parent / "fixtures/codex/basic.jsonl"
def test_parse_codex():
    r = parse_codex(FX)
    assert (r.session_id, r.cwd, r.git_branch) == ("C1", "D:\\dev\\projectd", "dev")
    assert [t.role for t in r.turns] == ["user", "assistant", "user"]
    assert [t.user_kind for t in r.turns] == ["human", None, "human"]
    a = r.turns[1]
    assert (a.text, a.reasoning, a.model, a.tokens_in, a.tokens_cache) == ("One test fails.", "will run pytest", "gpt-5.5-codex", 900, 300)
    assert len(r.tool_calls) == 2
    c, e = r.tool_calls
    assert (c.tool_class, c.key_arg, c.is_error, c.result_text, c.turn_seq) == ("shell", "pytest -q", True, "1 failed", 1)
    assert (e.tool_name, e.tool_class, e.key_arg, e.is_error) == ("exec_command", "shell", "sed -n 1,20p src/app.py", True)
def test_parse_tolerates_truncated_line():
    assert parse_codex(FX).bad_lines == 1
def test_reviewer_session_user_turns_are_agent():
    r = parse_codex(Path(__file__).parent / "fixtures/codex/reviewer.jsonl")
    assert [t.role for t in r.turns] == ["user", "assistant", "user"]
    assert [t.user_kind for t in r.turns] == ["agent", None, "agent"]
    assert r.turns[0].text.startswith("You are reviewing")
    assert all(not t.text.lstrip().startswith(("<environment_context>", "<user_instructions>", "# AGENTS.md instructions", "<recommended_plugins>", "<turn_aborted>")) for t in r.turns)
@pytest.mark.parametrize("opening", [
    "You are reviewing a diff.",
    "You are an adversarial reviewer.",
    "The following is the Codex agent history for this task.",
])
def test_codex_agent_openings_mark_every_user_turn(tmp_path, opening):
    path = tmp_path / "session.jsonl"
    rows = [
        {"timestamp": "2026-09-22T09:00:00Z", "type": "session_meta", "payload": {"id": "R2", "cwd": "D:\\dev\\projectd", "git": {"branch": "dev"}}},
        {"timestamp": "2026-09-22T09:00:01Z", "type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "<environment_context>x</environment_context>"}]}},
        {"timestamp": "2026-09-22T09:00:02Z", "type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": opening}]}},
        {"timestamp": "2026-09-22T09:00:03Z", "type": "response_item", "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ok"}]}},
        {"timestamp": "2026-09-22T09:00:04Z", "type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Also check the tests."}]}},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    r = parse_codex(path)
    assert [t.user_kind for t in r.turns if t.role == "user"] == ["agent", "agent"]


def test_patch_file_name_stops_at_an_escaped_line_break():
    from agent_lore.parsers.codex import _exec_name_and_key
    quoted = 'tools.apply_patch("*** Begin Patch\\n*** Update File: /a/b/runner.py\\n@@\\n-x")'
    assert _exec_name_and_key("exec", quoted) == ("apply_patch", "/a/b/runner.py")
    windows = 'tools.apply_patch("*** Update File: C:\\\\Users\\\\user\\\\m.md\\n+#")'
    assert _exec_name_and_key("exec", windows) == ("apply_patch", "C:\\Users\\user\\m.md")
    plain = "tools.apply_patch(\"*** Update File: /a/plain.py\n@@\")"
    assert _exec_name_and_key("exec", plain) == ("apply_patch", "/a/plain.py")
