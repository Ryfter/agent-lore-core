import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

from agent_lore.parsers import companions, native_id, session_file
from agent_lore.parsers.cursor import parse_cursor
from agent_lore.parsers.model import tool_class


def _varint(value: int) -> bytes:
    out = bytearray()
    while True:
        piece = value & 0x7F
        value >>= 7
        if value:
            out.append(piece | 0x80)
        else:
            out.append(piece)
            return bytes(out)


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _node(child_ids: list[str]) -> bytes:
    buf = bytearray()
    for child in child_ids:
        payload = bytes.fromhex(child)
        buf += _varint((1 << 3) | 2) + _varint(len(payload)) + payload
    return bytes(buf)


def _msg(role: str, content: object, mid: str | None = None) -> bytes:
    obj: dict[str, object] = {"role": role, "content": content}
    if mid:
        obj["id"] = mid
    return json.dumps(obj, separators=(",", ":")).encode()


def _write_store(path: Path, meta: dict, blobs: dict[str, bytes]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT)")
    con.execute("CREATE TABLE blobs(id TEXT PRIMARY KEY, data BLOB)")
    con.execute("INSERT INTO meta(key, value) VALUES ('0', ?)", [json.dumps(meta).encode().hex()])
    con.executemany("INSERT INTO blobs(id, data) VALUES (?, ?)", list(blobs.items()))
    con.commit()
    con.close()


def _sample(path: Path) -> None:
    system = _msg("system", "You are a coding agent.")
    info = _msg("user", "<user_info>\nOS: test\nWorkspace Path: /Users/dev/proj/demo\n</user_info>")
    query = _msg("user", "<timestamp>Friday</timestamp>\n<user_query>\nAdd a counter.\n</user_query>")
    assistant = _msg(
        "assistant",
        [
            {"type": "reasoning", "text": "Look at the app."},
            {"type": "redacted-reasoning", "data": "secret"},
            {"type": "text", "text": "Reading it."},
            {"type": "tool-call", "toolCallId": "call-1", "toolName": "Shell", "args": {"command": "pytest -q", "description": "test"}},
            {"type": "tool-call", "toolCallId": "call-2", "toolName": "Read", "args": {"path": "/Users/dev/proj/demo/app.py"}},
        ],
        "a1",
    )
    tool_ok = _msg(
        "tool",
        [{"type": "tool-result", "toolCallId": "call-1", "toolName": "Shell", "result": "1 passed", "experimental_content": []}],
        "t1",
    )
    tool_err = _msg(
        "tool",
        [{"type": "tool-result", "toolCallId": "call-2", "toolName": "Read", "result": "Error running tool: missing", "experimental_content": []}],
        "t2",
    )
    done = _msg("assistant", [{"type": "text", "text": "Done."}], "a2")
    branch = _node([_digest(assistant), _digest(tool_ok), _digest(tool_err), _digest(done)])
    root = _node([_digest(system), _digest(info), _digest(query), _digest(branch)])
    snapshot = b"print('not a transcript')\n"
    blobs = {
        _digest(system): system,
        _digest(info): info,
        _digest(query): query,
        _digest(assistant): assistant,
        _digest(tool_ok): tool_ok,
        _digest(tool_err): tool_err,
        _digest(done): done,
        _digest(branch): branch,
        _digest(root): root,
        _digest(snapshot): snapshot,
    }
    meta = {
        "agentId": "agent-1",
        "latestRootBlobId": _digest(root),
        "name": "counter",
        "createdAt": 1756958400000,
        "mode": "default",
    }
    _write_store(path, meta, blobs)


def test_parse_cursor_walks_the_blob_tree(tmp_path):
    path = tmp_path / "box" / "store.db"
    _sample(path)
    before = path.read_bytes()
    result = parse_cursor(path)
    assert path.read_bytes() == before
    assert result.session_id == "agent-1"
    assert result.cwd == "/Users/dev/proj/demo"
    assert result.started_at == "2025-09-04T04:00:00Z"
    assert [turn.role for turn in result.turns] == [
        "system",
        "user",
        "user",
        "assistant",
        "assistant",
    ]
    assert [turn.user_kind for turn in result.turns] == [None, "injected", "human", None, None]
    assert result.turns[2].text == "Add a counter."
    assert result.turns[3].reasoning == "Look at the app."
    assert "secret" not in (result.turns[3].reasoning or "")
    assert result.turns[3].text == "Reading it."
    shell, read = result.tool_calls
    assert (shell.tool_name, shell.tool_class, shell.key_arg, shell.is_error, shell.result_text, shell.turn_seq) == (
        "Shell",
        "shell",
        "pytest -q",
        False,
        "1 passed",
        3,
    )
    assert (read.tool_name, read.tool_class, read.key_arg, read.is_error, read.error_text) == (
        "Read",
        "read",
        "/Users/dev/proj/demo/app.py",
        True,
        "Error running tool: missing",
    )
    assert all(turn.role != "tool" for turn in result.turns)
    assert result.bad_lines == 0
    assert "not a transcript" not in " ".join(turn.text for turn in result.turns)


def test_cursor_entry_is_store_db(tmp_path):
    path = tmp_path / "box" / "store.db"
    _sample(path)
    wal = path.with_name("store.db-wal")
    shm = path.with_name("store.db-shm")
    wal.write_bytes(b"wal")
    shm.write_bytes(b"shm")
    assert session_file("cursor", path) is True
    assert native_id("cursor", path) == "box"
    assert sorted(item.name for item in companions("cursor", path)) == ["store.db-shm", "store.db-wal"]
    assert session_file("cursor", wal) is False
    assert session_file("cursor", path.with_name("meta.json")) is False


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Shell", "shell"),
        ("StrReplace", "edit"),
        ("ReadFile", "read"),
        ("ApplyPatch", "edit"),
    ],
)
def test_cursor_tool_names_classify(name, expected):
    assert tool_class(name) == expected


def test_unwalkable_store_is_an_empty_session(tmp_path):
    path = tmp_path / "box" / "store.db"
    _write_store(path, {"agentId": "missing", "latestRootBlobId": "ab" * 32, "createdAt": 1756958400000}, {})
    result = parse_cursor(path)
    assert result.turns == []
    assert result.tool_calls == []
    assert result.bad_lines == 1
    assert result.session_id == "missing"


def test_system_reminder_stays_injected_when_it_quotes_a_query(tmp_path):
    path = tmp_path / "box" / "store.db"
    user = _msg(
        "user",
        "<system-reminder>\nnote this\n<user_query>\nquoted\n</user_query>\n</system-reminder>",
    )
    root = _node([_digest(user)])
    _write_store(
        path,
        {"agentId": "agent-2", "latestRootBlobId": _digest(root), "createdAt": 1756958400000},
        {_digest(user): user, _digest(root): root},
    )
    result = parse_cursor(path)
    assert result.turns[0].user_kind == "injected"
    assert "note this" in result.turns[0].text
    assert result.turns[0].text != "quoted"


def test_wal_rows_are_read_from_a_copy(tmp_path):
    path = tmp_path / "box" / "store.db"
    path.parent.mkdir(parents=True)
    writer = sqlite3.connect(path)
    writer.execute("PRAGMA journal_mode=WAL")
    writer.execute("PRAGMA wal_autocheckpoint=0")
    writer.execute("CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT)")
    writer.execute("CREATE TABLE blobs(id TEXT PRIMARY KEY, data BLOB)")
    writer.commit()
    writer.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    # A live reader stops SQLite from checkpointing the WAL away on close.
    reader = sqlite3.connect(path)
    reader.execute("BEGIN")
    reader.execute("SELECT count(*) FROM meta")
    user = _msg("user", "hello from wal")
    root = _node([_digest(user)])
    meta = {"agentId": "wal-1", "latestRootBlobId": _digest(root), "createdAt": 1756958400000}
    writer.execute("INSERT INTO meta(key, value) VALUES ('0', ?)", [json.dumps(meta).encode().hex()])
    writer.executemany(
        "INSERT INTO blobs(id, data) VALUES (?, ?)",
        [(_digest(user), user), (_digest(root), root)],
    )
    writer.commit()
    writer.close()
    wal = path.with_name("store.db-wal")
    assert wal.is_file()
    # The db file alone does not contain the new rows. The copy must include the WAL.
    alone = tmp_path / "alone.db"
    alone.write_bytes(path.read_bytes())
    check = sqlite3.connect(alone)
    assert check.execute("SELECT count(*) FROM blobs").fetchone()[0] == 0
    check.close()
    before = path.read_bytes()
    wal_before = wal.read_bytes()
    try:
        result = parse_cursor(path)
        # Compare while the reader is still open. Closing the last connection
        # checkpoints the WAL into the db file, which is this test, not the parser.
        assert path.read_bytes() == before
        assert wal.read_bytes() == wal_before
    finally:
        reader.close()
    assert [turn.text for turn in result.turns] == ["hello from wal"]


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("TodoWrite", "plan"),
        ("todo_write", "plan"),
        ("update_plan", "plan"),
        ("AskUserQuestion", "ask"),
        ("ask_user_question", "ask"),
        ("CallMcpTool", "mcp"),
        ("CallDynamicTool", "mcp"),
        ("use_tool", "mcp"),
        ("mcp__server__tool", "mcp"),
        ("SendMessage", "subagent"),
        ("ReadLints", "other"),
        ("shell_command", "shell"),
        ("execute_pwsh", "shell"),
        ("TaskCreate", "plan"),
        ("view_image", "read"),
        ("get_command_or_subagent_output", "subagent"),
        ("mcp_example-mcp_list_items", "mcp"),
        ("mcp-fetch-fetch", "mcp"),
        ("fs_write", "edit"),
        ("list_directory", "search"),
    ],
)
def test_cross_agent_harness_tools_classify(name, expected):
    assert tool_class(name) == expected


def _root(child_ids: list[str], ts_ms: int | None) -> bytes:
    node = _node(child_ids)
    return node + (_varint((26 << 3) | 0) + _varint(ts_ms) if ts_ms is not None else b"")


def test_history_before_a_summary_is_recovered_in_time_order(tmp_path):
    # Cursor starts a new root after summarizing; earlier roots hold the history the latest root drops.
    first = _msg("user", "<user_query>Plan the work.</user_query>")
    reply = _msg("assistant", [{"type": "text", "text": "Here is the plan."}])
    more = _msg("user", "<user_query>Now build it.</user_query>")
    summary = _msg("user", "Your conversation was summarized. Here is the summary.")
    done = _msg("assistant", [{"type": "text", "text": "Built."}])
    blobs = {_digest(m): m for m in (first, reply, more, summary, done)}
    old = _root([_digest(first), _digest(reply)], 1_000_000)
    older_grown = _root([_digest(first), _digest(reply), _digest(more)], 2_000_000)
    latest = _root([_digest(summary), _digest(done)], 3_000_000)
    for node in (old, older_grown, latest):
        blobs[_digest(node)] = node
    path = tmp_path / "chats" / "ws" / "agent-7" / "store.db"
    meta = {"agentId": "agent-7", "latestRootBlobId": _digest(latest), "createdAt": 900_000}
    _write_store(path, meta, blobs)
    result = parse_cursor(path)
    assert [t.text for t in result.turns] == [
        "Plan the work.", "Here is the plan.", "Now build it.",
        "Your conversation was summarized. Here is the summary.", "Built.",
    ]
    assert [t.ts for t in result.turns] == [
        "1970-01-01T00:16:40Z", "1970-01-01T00:16:40Z", "1970-01-01T00:33:20Z",
        "1970-01-01T00:50:00Z", "1970-01-01T00:50:00Z",
    ]
    assert result.ended_at == "1970-01-01T00:50:00Z"
    assert result.bad_lines == 0


def test_a_message_saved_twice_under_one_id_is_one_turn(tmp_path):
    # Cursor re-saves a message with a different reasoning encoding; same id means same message.
    ask = _msg("user", "<user_query>List files.</user_query>")
    call = {"type": "tool-call", "toolCallId": "tc-1", "toolName": "Shell", "args": {"command": "ls"}}
    first = _msg("assistant", [{"type": "redacted-reasoning", "data": "x"}, call], mid="m-1")
    again = _msg("assistant", [{"type": "reasoning", "text": "", "signature": "y"}, call], mid="m-1")
    result = _msg("tool", [{"type": "tool-result", "toolCallId": "tc-1", "toolName": "Shell", "result": "a.txt"}])
    blobs = {_digest(m): m for m in (ask, first, again, result)}
    old = _root([_digest(ask), _digest(first), _digest(result)], 1_000_000)
    latest = _root([_digest(ask), _digest(again), _digest(result)], 2_000_000)
    blobs |= {_digest(old): old, _digest(latest): latest}
    path = tmp_path / "chats" / "ws" / "agent-8" / "store.db"
    _write_store(path, {"agentId": "agent-8", "latestRootBlobId": _digest(latest)}, blobs)
    parsed = parse_cursor(path)
    assert [t.role for t in parsed.turns] == ["user", "assistant"]
    assert [(c.call_id, c.result_text) for c in parsed.tool_calls] == [("tc-1", "a.txt")]


def test_task_notifications_are_injected_not_human(tmp_path):
    note = _msg("user", "<timestamp>Sunday</timestamp>\n<system_notification>\nThe following task has finished.\n"
                "<task>\nkind: shell\nstatus: error\n</task>\n</system_notification>\n"
                "<user_query>Briefly inform the user about the task result.</user_query>")
    real = _msg("user", "<timestamp>Sunday</timestamp>\n<user_query>Why did it fail?</user_query>")
    blobs = {_digest(m): m for m in (note, real)}
    root = _root([_digest(note), _digest(real)], 1_000_000)
    blobs[_digest(root)] = root
    path = tmp_path / "chats" / "ws" / "agent-9" / "store.db"
    _write_store(path, {"agentId": "agent-9", "latestRootBlobId": _digest(root)}, blobs)
    parsed = parse_cursor(path)
    assert [(t.user_kind, t.text) for t in parsed.turns][1] == ("human", "Why did it fail?")
    assert parsed.turns[0].user_kind == "injected"


def test_a_context_summary_is_injected_not_human():
    from agent_lore.parsers.cursor import _classify_user
    summary = "Your conversation was summarized due to context constraints. Here is the summary of the conversation so far:"
    assert _classify_user(summary)[1] == "injected"
    assert _classify_user("<user_query>Keep going</user_query>") == ("Keep going", "human")


def _without_a_tree(path: Path, noted: dict, *messages: bytes) -> None:
    _write_store(
        path,
        {"agentId": "agent-3", "latestRootBlobId": "", "createdAt": 1756958400000},
        {_digest(message): message for message in messages},
    )
    path.with_name("meta.json").write_text(json.dumps(noted), encoding="utf-8")


def test_a_chat_that_was_never_sent_is_empty_not_unreadable(tmp_path):
    path = tmp_path / "box" / "store.db"
    _without_a_tree(path, {"hasConversation": False}, _msg("system", "You are a coding agent."))
    result = parse_cursor(path)
    assert (result.turns, result.bad_lines, result.session_id) == ([], 0, "agent-3")


@pytest.mark.parametrize(
    ("noted", "reply"),
    [
        ({"hasConversation": True}, False),
        ({}, False),
        ({"hasConversation": False}, True),  # a reply is there, whatever the note says
    ],
)
def test_a_lost_tree_is_still_reported(tmp_path, noted, reply):
    path = tmp_path / "box" / "store.db"
    _without_a_tree(path, noted, _msg("assistant" if reply else "system", "Done."))
    assert parse_cursor(path).bad_lines == 1
