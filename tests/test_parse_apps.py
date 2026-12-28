"""Readers for the smaller stores: made-up records shaped like each tool's real ones."""
import json
import sqlite3

from agent_lore import parsers


def _jsonl(path, *records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def _db(path, tables: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    for name, (columns, rows) in tables.items():
        con.execute(f"CREATE TABLE {name} ({', '.join(columns)})")
        con.executemany(f"INSERT INTO {name} VALUES ({', '.join('?' * len(columns))})", rows)
    con.commit()
    con.close()
    return path


def _roles(result):
    return [(t.role, t.user_kind, t.text) for t in result.turns]


def test_perplexity_keeps_the_last_state_of_a_step_and_marks_failures(tmp_path):
    def item(ts, body, **extra):
        return {"type": "item", "ts": ts, "task": "t1", "turn": "a", "item": body, **extra}

    step = {"id": "s1", "kind": "step", "title": "Run tests", "tool_name": "bash"}
    path = _jsonl(
        tmp_path / "t1.jsonl",
        {"type": "session", "ts": "2026-01-01T00:00:00Z", "task": "t1", "folder": "/work/app", "account": "someone"},
        item("2026-01-01T00:00:01Z", {"id": "u1", "kind": "user_message", "text": "run the tests"}),
        item("2026-01-01T00:00:02Z", {**step, "status": "pending"}),
        item("2026-01-01T00:00:03Z", {**step, "status": "failed"},
             detail=[{"kind": "command", "text": "pytest -q"}, {"kind": "output", "text": "1 failed"}]),
        item("2026-01-01T00:00:04Z", {"id": "n1", "kind": "answer_markdown", "markdown": "One test fails."}),
    )

    got = parsers.PARSERS["perplexity"](path)

    assert (got.session_id, got.cwd, got.agent) == ("t1", "/work/app", "perplexity")
    assert _roles(got) == [("user", "human", "run the tests"), ("assistant", None, ""),
                           ("assistant", None, "One test fails.")]
    [call] = got.tool_calls
    assert (call.tool_class, call.key_arg, call.is_error, call.error_text) == ("shell", "pytest -q", True, "1 failed")
    assert "someone" not in "".join(t.raw_json for t in got.turns)
    assert not parsers.session_file("perplexity", tmp_path / "tasks.jsonl")


def test_copilot_events(tmp_path):
    def event(kind, **data):
        return {"type": kind, "timestamp": "2026-01-01T00:00:00Z", "data": data}

    path = _jsonl(
        tmp_path / "abc" / "events.jsonl",
        event("session.start", sessionId="abc", context={"cwd": "/work/app", "branch": "main"}),
        event("user.message", content="look at it", transformedContent="<injected>look at it", parentAgentTaskId="t"),
        event("assistant.message", content="Looking.", model="m1", outputTokens=7,
              toolRequests=[{"toolCallId": "c1", "name": "view", "arguments": {"path": "/work/app/a.py"}}]),
        event("tool.execution_complete", toolCallId="c1", success=False, result={"content": "no such file"}),
    )

    got = parsers.PARSERS["copilot"](path)

    assert (got.session_id, got.cwd, got.git_branch) == ("abc", "/work/app", "main")
    assert _roles(got) == [("user", "human", "look at it"), ("assistant", None, "Looking.")]
    assert (got.turns[1].model, got.turns[1].tokens_out) == ("m1", 7)
    assert [(c.tool_class, c.is_error, c.error_text) for c in got.tool_calls] == [("read", True, "no such file")]
    assert not parsers.session_file("copilot", tmp_path / "session-store.db")


def test_pi_messages(tmp_path):
    def message(**body):
        return {"type": "message", "id": "x", "timestamp": "2026-01-01T00:00:00Z", "message": body}

    path = _jsonl(
        tmp_path / "s.jsonl",
        {"type": "session", "id": "pi-1", "cwd": "/work/app", "timestamp": "2026-01-01T00:00:00Z"},
        message(role="user", content=[{"type": "text", "text": "list files"}]),
        message(role="assistant", model="m1", usage={"input": 3, "output": 4},
                content=[{"type": "thinking", "thinking": "easy"},
                         {"type": "toolCall", "id": "c1", "name": "bash", "arguments": {"command": "ls"}}]),
        message(role="toolResult", toolCallId="c1", isError=False, content=[{"type": "text", "text": "a.py"}]),
    )

    got = parsers.PARSERS["pi"](path)

    assert (got.session_id, got.cwd) == ("pi-1", "/work/app")
    assert [t.role for t in got.turns] == ["user", "assistant"]
    assert (got.turns[1].reasoning, got.turns[1].tokens_in) == ("easy", 3)
    assert [(c.key_arg, c.result_text, c.is_error) for c in got.tool_calls] == [("ls", "a.py", False)]


def test_lmstudio_reads_the_selected_version(tmp_path):
    path = tmp_path / "123.conversation.json"
    path.write_text(json.dumps({
        "createdAt": 1767225600000, "lastUsedModel": {"identifier": "local-model"},
        "messages": [
            {"currentlySelected": 1, "versions": [
                {"role": "user", "content": [{"type": "text", "text": "first try"}]},
                {"role": "user", "content": [{"type": "text", "text": "second try"}]}]},
            {"currentlySelected": 0, "versions": [{"role": "assistant", "steps": [
                {"type": "contentBlock", "content": [{"type": "text", "text": "Hello "},
                                                     {"type": "text", "text": "there."}]},
                {"type": "debugInfoBlock"}]}]},
        ],
    }), encoding="utf-8")

    got = parsers.PARSERS["lmstudio"](path)

    assert _roles(got) == [("user", "human", "second try"), ("assistant", None, "Hello there.")]
    assert (got.turns[1].model, got.started_at) == ("local-model", "2026-01-01T00:00:00Z")


def test_grok_agent_daemon_transcripts(tmp_path):
    path = _jsonl(
        tmp_path / "g1.jsonl",
        {"role": "user", "message": {"content": [{"type": "text", "text": "<user_query>\nfix it\n</user_query>"}]}},
        {"role": "assistant", "message": {"content": [
            {"type": "text", "text": "Fixing."}, {"type": "tool_use", "name": "Shell", "input": {"command": "make"}}]}},
        {"type": "turn_ended", "status": "success"},
    )

    got = parsers.PARSERS["grok_bot"](path)

    assert _roles(got) == [("user", "human", "fix it"), ("assistant", None, "Fixing.")]
    assert [(c.tool_class, c.key_arg) for c in got.tool_calls] == [("shell", "make")]


def test_kiro_cli_database(tmp_path):
    history = [
        {"user": {"content": {"Prompt": {"prompt": "what is here"}}, "timestamp": "2026-01-01T00:00:00Z"},
         "assistant": {"ToolUse": {"content": "", "tool_uses": [
             {"id": "c1", "name": "fs_read", "args": {"path": "/work/app"}}]}}},
        {"user": {"content": {"ToolUseResults": {"tool_use_results": [
            {"tool_use_id": "c1", "content": [{"Text": "denied"}], "status": "Error"}]}}},
         "assistant": {"Response": {"content": "I could not read it."}}},
    ]
    path = _db(tmp_path / "data.sqlite3", {"conversations_v2": (
        ["key", "conversation_id", "value", "created_at", "updated_at"],
        [("/work/app", "k1", json.dumps({"history": history}), 1767225600000, 1767225600000)])})

    [got] = parsers.PARSERS["kiro_cli_db"](path)

    assert (got.session_id, got.cwd) == ("k1", "/work/app")
    assert [t.role for t in got.turns] == ["user", "assistant", "assistant"]
    assert [(c.tool_name, c.is_error, c.error_text) for c in got.tool_calls] == [("fs_read", True, "denied")]


def test_anythingllm_unsloth_and_omi_databases(tmp_path):
    anything = _db(tmp_path / "anythingllm.db", {"workspace_chats": (
        ["id", "workspaceId", "prompt", "response", "include", "createdAt", "thread_id"],
        [(1, 2, "hi", json.dumps({"text": "hello"}), 1, 1767225600000, None),
         (2, 2, "again", json.dumps({"text": "still here"}), 1, 1767225601000, 5)])})
    unsloth = _db(tmp_path / "studio.db", {"chat_messages": (
        ["id", "thread_id", "role", "content_json", "created_at"],
        [("m1", "th", "user", json.dumps([{"type": "text", "text": "hi"}]), 1767225600000),
         ("m2", "th", "assistant", json.dumps([{"type": "text", "text": "hello"}]), 1767225601000)])})
    omi = _db(tmp_path / "omi-agentd.sqlite3", {"conversation_turns": (
        ["conversation_id", "turn_id", "role", "content", "created_at_ms", "turn_seq"],
        [("c", "2", "assistant", "hello", 1767225601000, 2), ("c", "1", "user", "hi", 1767225600000, 1)])})

    threads = parsers.PARSERS["anythingllm"](anything)
    [studio] = parsers.PARSERS["unsloth"](unsloth)
    [agent] = parsers.PARSERS["omi_agent"](omi)

    assert [(s.session_id, [t.text for t in s.turns]) for s in threads] == [
        ("2", ["hi", "hello"]), ("2-5", ["again", "still here"])]
    for got in (studio, agent):
        assert _roles(got) == [("user", "human", "hi"), ("assistant", None, "hello")]
        assert got.started_at == "2026-01-01T00:00:00Z"


def test_cursor_sdk_takes_the_newest_message_from_the_index_beside_the_store(tmp_path):
    folder = tmp_path / "hash"
    message = json.dumps({"role": "user", "content": "do the thing"}).encode()
    meta = json.dumps({"agentId": "agent-1", "latestRootBlobId": ""}).encode().hex()
    store = _db(folder / "agents" / "agent-1-hashed" / "store.db",  # not the id itself
                {"meta": (["key", "value"], [("0", meta)]), "blobs": (["id", "data"], [("m1", message)])})
    _db(folder / "index.db", {"agents": (["agent_id", "workspace_ref", "latest_checkpoint_ref_json"],
                                         [("agent-1", "/work/app", json.dumps({"blobId": "m1"}))])})

    got = parsers.PARSERS["cursor_sdk"](store)

    assert (got.agent, got.session_id, got.cwd, got.bad_lines) == ("cursor_sdk", "agent-1", "/work/app", 0)
    assert _roles(got) == [("user", "human", "do the thing")]
    assert folder / "index.db" in parsers.companions("cursor_sdk", store)
    assert parsers.session_file("cursor_sdk", store) and not parsers.session_file("cursor_sdk", folder / "index.db")


def test_cursor_failures_are_read_from_the_outcome_noted_beside_the_result(tmp_path):
    def noted(n, **note):
        return {"role": "tool", "content": [{"type": "tool-result", "toolCallId": f"c{n}", "result": "output"}],
                "providerOptions": {"cursor": {"highLevelToolCallResult": note}}}

    calls = [{"type": "tool-call", "toolCallId": f"c{n}", "toolName": "Shell", "args": {}} for n in (1, 2, 3)]
    messages = [{"role": "assistant", "content": calls},
                noted(1, isError=True, output={"success": {}}),
                noted(2, isError=False, output={"failure": {}, "isBackground": False}),
                noted(3, isError=False, output={"success": {}})]
    tree = b"".join(bytes([0x0A, 32]) + bytes([n]) * 32 for n in range(len(messages)))
    blobs = [("root", tree)] + [((bytes([n]) * 32).hex(), json.dumps(m).encode()) for n, m in enumerate(messages)]
    meta = json.dumps({"agentId": "a", "latestRootBlobId": "root"}).encode().hex()
    store = _db(tmp_path / "a" / "store.db", {"meta": (["key", "value"], [("0", meta)]), "blobs": (["id", "data"], blobs)})

    got = parsers.PARSERS["cursor"](store)

    assert [c.is_error for c in got.tool_calls] == [True, True, False]


def test_copilot_shell_tools_count_as_shell_on_every_platform():
    from agent_lore.parsers.model import tool_class

    assert {tool_class(n) for n in ("powershell", "read_powershell", "bash", "read_bash")} == {"shell"}
