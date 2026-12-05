# tests/test_parse_new_stores.py — Cursor editor, Antigravity conversation dbs, Kiro workspace and editor (synthetic)
import json
import sqlite3
from pathlib import Path
from dataclasses import replace

from agent_lore.collect import collect
from agent_lore.config import Config
from agent_lore.db import connect
from agent_lore.ingest import ingest
from agent_lore.parsers import PARSERS, session_file
from agent_lore.parsers.cursor_editor import parse_cursor_editor
from agent_lore.parsers.gemini import parse_antigravity_db
from agent_lore.parsers.kiro_ide import parse_kiro_ide
from agent_lore.parsers.kiro_workspace import parse_kiro_workspace
from agent_lore.sources import SourceDef


# ---- a tiny protobuf writer: a message is a list of (field, value); value is int, str, bytes or a nested list
def _varint(n):
    out = bytearray()
    while True:
        byte, n = n & 0x7F, n >> 7
        out.append(byte | (0x80 if n else 0))
        if not n:
            return bytes(out)


def _pb(fields):
    out = bytearray()
    for number, value in fields:
        if isinstance(value, int):
            out += _varint(number << 3) + _varint(value)
            continue
        data = _pb(value) if isinstance(value, list) else value.encode() if isinstance(value, str) else value
        out += _varint(number << 3 | 2) + _varint(len(data)) + data
    return bytes(out)


def _meta(seconds, call=None):
    meta = [(1, [(1, seconds), (2, 5_000_000)])]
    if call:
        meta.append((4, [(1, call[0]), (2, call[1]), (3, "{}")]))
    return (5, meta)


def _conversation_db(path, steps):
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE steps (idx INTEGER PRIMARY KEY, step_type INTEGER, status INTEGER, step_payload BLOB)")
    con.executemany("INSERT INTO steps VALUES (?, ?, ?, ?)", [(i, t, s, _pb(p)) for i, (t, s, p) in enumerate(steps)])
    con.commit()
    con.close()


_STEPS = [
    (14, 3, [(1, 14), _meta(1_800_000_000), (19, [(2, "<USER_REQUEST>\nTidy the readme\n</USER_REQUEST>")])]),
    (15, 3, [(1, 15), _meta(1_800_000_001), (20, [
        (1, "Looking first."), (3, "plan the read"),
        (7, [(1, "call_a"), (2, "view_file"), (3, json.dumps({"AbsolutePath": "/w/README.md"}))]),
        (7, [(1, "call_b"), (2, "run_command"), (3, json.dumps({"CommandLine": "ls", "Cwd": "/w"}))]),
    ])]),
    # the second call's output is stored first; pairing goes by call id
    (21, 7, [(1, 21), _meta(1_800_000_002, ("call_b", "run_command")), (28, [(21, [(1, "ls: denied")])])]),
    (8, 3, [(1, 8), _meta(1_800_000_003, ("call_a", "view_file")), (14, [(1, "file:///w/README.md"), (2, "# Readme\nA longer body of file text.")])]),
    (90, 3, [(1, 90), _meta(1_800_000_004), (103, [(1, "<reminder>stay on task</reminder>")])]),
    (15, 3, [(1, 15), _meta(1_800_000_005), (20, [(1, "Done.")])]),
]


def test_antigravity_db_steps_become_turns_and_paired_calls(tmp_path):
    result = parse_antigravity_db(tmp_path / "conversations" / "c1.db")  # missing file: empty, no crash
    assert result.turns == []
    _conversation_db(tmp_path / "conversations" / "c1.db", _STEPS)
    result = parse_antigravity_db(tmp_path / "conversations" / "c1.db")
    assert [(t.role, t.text) for t in result.turns] == [
        ("user", "Tidy the readme"), ("assistant", "Looking first."),
        ("system", "<reminder>stay on task</reminder>"), ("assistant", "Done."),
    ]
    assert result.turns[1].reasoning == "plan the read"
    assert result.turns[0].ts == "2027-01-15T08:00:00.005Z"
    a, b = result.tool_calls
    assert (a.call_id, a.tool_class, a.key_arg, a.result_text, a.is_error) == (
        "call_a", "read", "/w/README.md", "# Readme\nA longer body of file text.", False)
    assert (b.call_id, b.tool_class, b.result_text, b.is_error) == ("call_b", "shell", "ls: denied", True)
    assert result.session_id == "c1" and result.cwd == "/w"


def test_conversation_db_is_the_session_only_without_a_readable_transcript(tmp_path):
    root = tmp_path / "gemini"
    for folder in ("", "antigravity-backup"):
        _conversation_db(root / folder / "conversations" / "c1.db", _STEPS)
    main, backup = root / "conversations/c1.db", root / "antigravity-backup/conversations/c1.db"
    assert session_file("gemini", main) and not session_file("gemini", backup)  # one copy per conversation
    transcript = root / "brain/c1/.system_generated/logs/transcript_full.jsonl"
    transcript.parent.mkdir(parents=True)
    transcript.write_text("")
    assert session_file("gemini", main) and not session_file("gemini", transcript)  # empty transcript
    transcript.write_text('{"type": "USER_INPUT", "content": "hi"}\n')
    assert not session_file("gemini", main) and session_file("gemini", transcript)


def _editor_db(root, chats, folders):
    """chats: {chat id: (workspace id, [bubbles], extra composer fields)}; folders: {workspace id: folder uri}."""
    path = root / "globalStorage" / "state.vscdb"
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE cursorDiskKV (key TEXT PRIMARY KEY, value BLOB)")
    con.execute("CREATE TABLE composerHeaders (composerId TEXT, workspaceId TEXT)")
    rows = []
    for chat, (workspace, bubbles, extra) in chats.items():
        headers = [{"bubbleId": b["bubbleId"], "type": b["type"]} for b in bubbles]
        rows.append((f"composerData:{chat}", json.dumps({"composerId": chat, "createdAt": 1_800_000_000_000,
                                                         "fullConversationHeadersOnly": headers, **extra})))
        rows += [(f"bubbleId:{chat}:{b['bubbleId']}", json.dumps(b)) for b in bubbles]
        con.execute("INSERT INTO composerHeaders VALUES (?, ?)", [chat, workspace])
    rows.append(("composerData:draft", json.dumps({"composerId": "draft", "fullConversationHeadersOnly": []})))
    con.executemany("INSERT INTO cursorDiskKV VALUES (?, ?)", rows)
    con.commit()
    con.close()
    for workspace, uri in folders.items():
        meta = root / "workspaceStorage" / workspace / "workspace.json"
        meta.parent.mkdir(parents=True)
        meta.write_text(json.dumps({"folder": uri}))
    return path


def _bubbles(prefix):
    return [
        {"bubbleId": f"{prefix}1", "type": 1, "text": "<user_query>\nList the files\n</user_query>",
         "createdAt": "2026-10-01T10:00:00.000Z"},
        {"bubbleId": f"{prefix}2", "type": 2, "text": "Listing.", "thinking": {"text": "use ls"},
         "tokenCount": {"inputTokens": 10, "outputTokens": 2}, "modelInfo": {"modelName": "default"},
         "createdAt": "2026-10-01T10:00:01.000Z"},
        {"bubbleId": f"{prefix}3", "type": 2, "createdAt": "2026-10-01T10:00:02.000Z", "toolFormerData": {
            "name": "run_terminal_command_v2", "toolCallId": "t1", "rawArgs": json.dumps({"command": "ls"}),
            "status": "error", "error": json.dumps({"message": "denied"})}},
        {"bubbleId": f"{prefix}4", "type": 2, "createdAt": "2026-10-01T10:00:03.000Z", "toolFormerData": {
            "name": "read_file_v2", "toolCallId": "t2", "rawArgs": json.dumps({"target_file": "a.py"}),
            "status": "completed", "result": json.dumps({"contents": "x = 1"})}},
    ]


def test_cursor_editor_db_holds_many_chats(tmp_path):
    root = tmp_path / "cursor" / "ide"
    path = _editor_db(root, {
        "chat-a": ("ws1", _bubbles("a"), {}),
        "chat-b": ("ws2", _bubbles("b")[:2], {"subagentInfo": {"parentComposerId": "chat-a"}}),
    }, {"ws1": "file:///d%3A/Dev/ProjectB"})
    assert session_file("cursor", path)
    a, b = parse_cursor_editor(path)  # the draft with no messages is left out
    assert (a.session_id, a.cwd, b.cwd) == ("chat-a", "d:/Dev/ProjectB", None)
    assert [(t.role, t.text, t.user_kind) for t in a.turns] == [("user", "List the files", "human"), ("assistant", "Listing.", None)]
    assert (a.turns[1].reasoning, a.turns[1].tokens_in, a.turns[1].model) == ("use ls", 10, None)
    run, read = a.tool_calls
    assert (run.turn_seq, run.tool_class, run.key_arg, run.is_error, run.error_text) == (1, "shell", "ls", True, '{"message": "denied"}')
    assert (read.tool_class, read.result_text, read.is_error) == ("read", '{"contents": "x = 1"}', False)
    assert a.started_at == "2027-01-15T08:00:00Z" and a.ended_at == "2026-10-01T10:00:03.000Z"
    assert all(t.is_subagent for t in b.turns) and not any(t.is_subagent for t in a.turns)


def test_ingest_writes_each_chat_and_excludes_by_chat(tmp_path):
    home = tmp_path / "home"
    _editor_db(home / "ide", {"chat-a": ("ws1", _bubbles("a"), {}), "chat-b": ("ws2", _bubbles("b"), {})},
               {"ws1": "file:///d%3A/Dev/ProjectB", "ws2": "file:///d%3A/Dev/Secret"})
    cfg = Config(machine="archive-host", data_dir=tmp_path / "data", dev_roots=["d:/Dev"])
    src = SourceDef("cursor", {p: ["~/ide"] for p in ("darwin", "linux", "win32")},
                    ["globalStorage/state.vscdb", "workspaceStorage/*/workspace.json"], subdir="ide")
    collect(cfg, [src], home=home)
    first = ingest(cfg)
    assert (first["files"], first["sessions"], first["errors"]) == (1, 2, 0)
    con = connect(cfg)
    assert con.execute("select sid, project from sessions order by sid").fetchall() == [
        ("cursor:archive-host:chat-a", "ProjectB"), ("cursor:archive-host:chat-b", "Secret")]
    con.close()
    assert ingest(cfg)["skipped"] == 1
    out = replace(cfg, exclude_cwds=("*/Secret*",))
    second = ingest(out)  # patterns changed: re-parse, keep chat-a only
    assert (second["sessions"], second["excluded"]) == (1, 1)
    con = connect(cfg)
    assert con.execute("select sid from sessions").fetchall() == [("cursor:archive-host:chat-a",)]
    assert con.execute("select count(*) from turns where sid = 'cursor:archive-host:chat-b'").fetchone()[0] == 0
    con.close()
    assert ingest(out)["skipped"] == 1
    assert ingest(cfg)["sessions"] == 2  # and back


def _lines(*payloads):
    return "\n".join(json.dumps({"id": str(i), "timestamp": f"2026-09-01T06:00:0{i}.000Z", "payload": p})
                     for i, p in enumerate(payloads))


def test_kiro_workspace_session_and_subagent(tmp_path):
    folder = tmp_path / "kiro/sessions/abc123/sess_1"
    (folder / "sub-executions").mkdir(parents=True)
    (folder / "session.json").write_text(json.dumps({"workspacePaths": ["d:\\Dev\\ProjectB"], "createdAt": "2026-09-01T05:59:00.000Z"}))
    (folder / "messages.jsonl").write_text(_lines(
        {"type": "session_start", "content": "You are Kiro."},
        {"type": "user", "content": "Fix the test"},
        {"type": "turn_start", "executionId": "e1"},
        {"type": "assistant", "content": "...", "operationType": "Reasoning"},
        {"type": "assistant", "content": "Reading it.", "operationType": "Say"},
        {"type": "tool_call", "toolCallId": "k1", "toolName": "execute_pwsh", "args": {"command": "pytest"}},
        {"type": "tool_result", "toolCallId": "k1", "content": "1 failed", "success": False},
        {"type": "assistant", "content": "It fails.", "operationType": "Say"},
        {"type": "usage_summary", "status": "done"},
    ) + '\n{"id": "9", "payload": {"type": "user", "content": "cut of')
    (folder / "sub-executions" / "sub9.jsonl").write_text(_lines({"type": "assistant", "content": "Sub work.", "operationType": "Say"}))
    main, sub = folder / "messages.jsonl", folder / "sub-executions" / "sub9.jsonl"
    assert session_file("kiro", main) and session_file("kiro", sub) and not session_file("kiro", folder / "session.json")
    result = PARSERS["kiro"](main)
    assert [(t.role, t.text) for t in result.turns] == [
        ("system", "You are Kiro."), ("user", "Fix the test"), ("assistant", "Reading it.\n\nIt fails.")]
    (call,) = result.tool_calls
    assert (call.turn_seq, call.tool_class, call.key_arg, call.is_error, call.result_text) == (2, "shell", "pytest", True, "1 failed")
    assert (result.session_id, result.cwd, result.bad_lines, result.started_at) == ("sess_1", "d:\\Dev\\ProjectB", 1, "2026-09-01T05:59:00.000Z")
    child = parse_kiro_workspace(sub)
    assert (child.session_id, child.cwd, child.turns[0].is_subagent) == ("sub9", "d:\\Dev\\ProjectB", True)


def test_kiro_editor_v1_chat_unless_migrated(tmp_path):
    folder = tmp_path / "kiro/ide/workspace-sessions/ZDpcRGV2"  # base64 of d:\Dev
    folder.mkdir(parents=True)
    chat = {"sessionId": "s1", "history": [
        {"message": {"role": "user", "content": [{"type": "text", "text": "How do I add a tool?"}], "id": "m1"}},
        {"message": {"role": "assistant", "content": "Like this.", "id": "m2"}, "executionId": "x1"},
    ]}
    (folder / "s1.json").write_text(json.dumps(chat))
    (folder / "s2.json").write_text(json.dumps({**chat, "sessionId": "s2"}))
    (folder / "._migration-s2.json").write_text("{}")
    (folder / "sessions.json").write_text("[]")
    assert session_file("kiro", folder / "s1.json")
    assert not session_file("kiro", folder / "s2.json") and not session_file("kiro", folder / "sessions.json")
    result = parse_kiro_ide(folder / "s1.json")
    assert [(t.role, t.text, t.user_kind) for t in result.turns] == [
        ("user", "How do I add a tool?", "human"), ("assistant", "Like this.", None)]
    assert (result.session_id, result.cwd) == ("s1", "d:\\Dev")


def test_ingest_prunes_a_file_that_stopped_being_an_entry(tmp_path):
    home = tmp_path / "home"
    transcript = home / ".gemini/antigravity-cli/brain/c1/.system_generated/logs/transcript_full.jsonl"
    transcript.parent.mkdir(parents=True)
    transcript.write_text('{"type": "USER_INPUT", "content": "hi"}\n')
    cfg = Config(machine="laptop", data_dir=tmp_path / "data", dev_roots=[])
    src = SourceDef("gemini", {p: ["~/.gemini/antigravity-cli"] for p in ("darwin", "linux", "win32")},
                    ["brain/*/.system_generated/logs/*.jsonl"])
    collect(cfg, [src], home=home)
    assert ingest(cfg)["sessions"] == 1
    con = connect(cfg)
    (raw,) = con.execute("select raw_path from files").fetchone()
    con.close()
    with open(raw, "w"):
        pass  # now empty: no longer a session
    counts = ingest(cfg)
    assert (counts["pruned"], counts["errors"]) == (1, 0)
    con = connect(cfg)
    assert con.execute("select count(*) from sessions").fetchone()[0] == 0
    assert con.execute("select count(*) from files").fetchone()[0] == 0
    con.close()
    Path(raw).unlink()  # gone from disk: nothing left to prune, nothing else touched
    assert ingest(cfg)["pruned"] == 0
