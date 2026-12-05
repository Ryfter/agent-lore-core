import json
from pathlib import Path
from agent_lore.parsers.claude_code import parse_claude_code
FX = Path(__file__).parent / "fixtures/claude_code/basic.jsonl"
def test_parse_basic():
    r = parse_claude_code(FX)
    assert (r.session_id, r.cwd, r.git_branch) == ("S1", "/Users/user/Dev/ProjectA", "main")
    assert [t.role for t in r.turns] == ["user", "assistant", "assistant", "system", "user", "assistant", "user", "assistant", "user", "assistant", "user", "assistant", "user"]
    assert [t.user_kind for t in r.turns] == ["human", None, None, None, "human", None, "injected", None, "human", None, "human", None, "human"]
    a1 = r.turns[1]
    assert a1.reasoning == "Need to read foo.py" and a1.text == "Reading it." and a1.tokens_in == 100 and a1.tokens_cache == 50
    t1, t2 = r.tool_calls
    assert (t1.tool_name, t1.tool_class, t1.key_arg, t1.is_error, t1.error_text) == ("Read", "read", "/Users/user/Dev/ProjectA/src/foo.py", True, "File does not exist.")
    assert (t2.tool_class, t2.key_arg, t2.result_text, t2.is_error) == ("shell", "ls src", "bar.py", False)
    assert (r.started_at, r.ended_at) == ("2026-09-20T10:00:00Z", "2026-09-20T10:01:12Z")
def test_parse_tolerates_truncated_line():
    assert parse_claude_code(FX).bad_lines == 1
def test_user_kind_from_origin_meta_and_legacy_prefixes():
    r = parse_claude_code(Path(__file__).parent / "fixtures/claude_code/user_kind.jsonl")
    assert [(t.role, t.user_kind) for t in r.turns] == [
        ("user", "injected"),   # origin.kind task-notification
        ("user", "human"),      # origin human, promptSource typed
        ("user", "injected"),   # isMeta skill text, even with origin human
        ("user", "agent"),      # isSidechain beats isMeta and origin
        ("user", "injected"),   # human origin but <command-name>
        ("user", "injected"),   # human origin but <command-message>
        ("user", "injected"),   # origin coordinator
        ("user", "injected"),   # origin peer
        ("user", "injected"),   # origin auto-continuation
        ("user", "injected"),   # promptSource sdk
        ("user", "injected"),   # promptSource system, no origin
        ("user", "human"),      # origin human wins over promptSource system
        ("user", "injected"),   # legacy <task-notification>
        ("user", "injected"),   # legacy <command- after whitespace
        ("user", "injected"),   # legacy <local-command
        ("user", "injected"),   # legacy [pacekeeper
        ("user", "injected"),   # legacy [SYSTEM NOTIFICATION
        ("user", "injected"),   # legacy <system-reminder>
        ("user", "injected"),   # legacy skill preface
        ("user", "injected"),   # legacy caveat preface
        ("user", "human"),      # older line, no origin, ordinary text
        ("assistant", None),
        ("user", "human"),      # queued human
    ]
def test_compact_summary_and_interrupt_lines_are_injected(tmp_path):
    def rec(i, text, **extra):
        return json.dumps({"type": "user", "uuid": f"u{i}", "sessionId": "S9", "timestamp": f"2026-09-20T10:00:0{i}Z",
                           "message": {"role": "user", "content": [{"type": "text", "text": text}]}, **extra})
    f = tmp_path / "s.jsonl"
    f.write_text("\n".join([
        rec(1, "This session is being continued from a previous conversation that ran out of context.",
            isCompactSummary=True, isVisibleInTranscriptOnly=True),
        rec(2, "[Request interrupted by user]"),
        rec(3, "[Request interrupted by user for tool use]"),
        rec(4, "please carry on"),
    ]) + "\n")
    assert [t.user_kind for t in parse_claude_code(f).turns] == ["injected", "injected", "injected", "human"]
