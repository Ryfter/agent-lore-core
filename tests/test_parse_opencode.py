# tests/test_parse_opencode.py — OpenCode snapshot (synthetic schema and rows built here, none copied from a real db)
import json
import sqlite3
import warnings
from dataclasses import replace
from pathlib import Path

from agent_lore.collect import collect
from agent_lore.config import Config
from agent_lore.db import connect
from agent_lore.detect import run_rules
from agent_lore.ingest import ingest
from agent_lore.parsers import NATIVE_ID, PARSER_VERSION, PARSERS, session_file
from agent_lore.parsers.model import tool_class
from agent_lore.parsers.opencode import KNOWN_MIGRATION, parse_opencode
from agent_lore.sources import SourceDef

# Column names come from the real schema (read with `sqlite3 -readonly … .schema`), not from its rows.
_SCHEMA = """
CREATE TABLE session (id text PRIMARY KEY, project_id text NOT NULL, parent_id text, directory text NOT NULL,
  title text NOT NULL, cost real DEFAULT 0 NOT NULL, tokens_input integer DEFAULT 0 NOT NULL,
  tokens_output integer DEFAULT 0 NOT NULL, model text, time_created integer NOT NULL, time_updated integer NOT NULL);
CREATE TABLE message (id text PRIMARY KEY, session_id text NOT NULL, time_created integer NOT NULL,
  time_updated integer NOT NULL, data text NOT NULL);
CREATE TABLE part (id text PRIMARY KEY, message_id text NOT NULL, session_id text NOT NULL,
  time_created integer NOT NULL, time_updated integer NOT NULL, data text NOT NULL);
CREATE TABLE migration (id TEXT PRIMARY KEY, time_completed INTEGER NOT NULL);
"""

T0 = 1_800_000_000_000  # epoch ms


def _db(path: Path, sessions, migration: str = KNOWN_MIGRATION) -> Path:
    """sessions: [(id, parent_id, directory, [(role, message_data, [part_data, ...])])]"""
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.executescript(_SCHEMA)
    con.execute("INSERT INTO migration VALUES (?, ?)", (migration, T0))
    tick = 0
    for sid, parent, directory, messages in sessions:
        con.execute("INSERT INTO session (id, project_id, parent_id, directory, title, time_created, time_updated) "
                    "VALUES (?, 'p', ?, ?, 't', ?, ?)", (sid, parent, directory, T0, T0 + 9000))
        for index, (role, data, parts) in enumerate(messages):
            mid = f"{sid}-m{index}"
            tick += 1000
            con.execute("INSERT INTO message VALUES (?, ?, ?, ?, ?)",
                        (mid, sid, T0 + tick, T0 + tick, json.dumps({"role": role, **data})))
            for n, part in enumerate(parts):
                con.execute("INSERT INTO part VALUES (?, ?, ?, ?, ?, ?)",
                            (f"{mid}-p{n}", mid, sid, T0 + tick + n, T0 + tick + n, json.dumps(part)))
    con.commit()
    con.close()
    return path


def _main_session():
    return ("ses_a", None, "/w/app", [
        ("user", {}, [{"type": "text", "text": "Tidy the readme"}]),
        ("assistant", {"modelID": "model-x", "tokens": {"input": 10, "output": 4, "reasoning": 2, "cache": {"read": 7, "write": 1}}}, [
            {"type": "step-start"},
            {"type": "reasoning", "text": "check the file first"},
            {"type": "text", "text": "Looking."},
            {"type": "tool", "callID": "c1", "tool": "bash",
             "state": {"status": "error", "input": {"command": "ls /nope"}, "output": "", "error": "no such dir"}},
            {"type": "tool", "callID": "c2", "tool": "read",
             "state": {"status": "completed", "input": {"filePath": "/w/app/README.md"}, "output": "# App"}},
            {"type": "patch", "hash": "abc", "files": ["/w/app/README.md"]},
            {"type": "step-finish", "tokens": {"input": 1}},
        ]),
        ("assistant", {"modelID": "model-x"}, [
            {"type": "tool", "callID": "c3", "tool": "edit",
             "state": {"status": "running", "input": {"filePath": "/w/app/README.md"}}},
            {"type": "text", "text": "Done."},
        ]),
    ])


def test_registered_like_the_other_parsers(tmp_path):
    path = _db(tmp_path / "opencode" / "opencode.db", [_main_session()])
    assert PARSERS["opencode"] is parse_opencode and PARSER_VERSION["opencode"] >= 1
    assert session_file("opencode", path) and not session_file("opencode", path.with_name("opencode.db-wal"))
    assert NATIVE_ID["opencode"](path) == "opencode"


def test_one_result_per_session_with_turns_tools_and_tokens(tmp_path):
    sub = ("ses_b", "ses_a", "/w/app", [("user", {}, [{"type": "text", "text": "Find usages"}])])
    path = _db(tmp_path / "opencode.db", [sub, _main_session(), ("ses_empty", None, "/w/x", [])])
    results = parse_opencode(path)
    assert [r.session_id for r in results] == ["ses_a", "ses_b"]  # empty session left out, sorted by id
    a, b = results
    assert (a.agent, a.cwd, a.git_branch) == ("opencode", "/w/app", None)
    assert a.started_at == "2027-01-15T08:00:00Z" and a.ended_at == "2027-01-15T08:00:09Z"
    assert [(t.role, t.text) for t in a.turns] == [("user", "Tidy the readme"), ("assistant", "Looking."), ("assistant", "Done.")]
    first = a.turns[1]
    assert (first.reasoning, first.model, first.tokens_in, first.tokens_out, first.tokens_cache) == ("check the file first", "model-x", 10, 4, 7)
    assert first.ts == "2027-01-15T08:00:03Z"  # the sub-agent session was inserted first and a.turns[0].user_kind == "human"
    assert [t.seq for t in a.turns] == [0, 1, 2]  # step-* and patch parts add no turns
    bash, read, edit = a.tool_calls
    assert (bash.call_id, bash.turn_seq, bash.tool_class, bash.key_arg) == ("c1", 1, "shell", "ls /nope")
    assert (bash.is_error, bash.error_text) == (True, "no such dir")
    assert (read.tool_class, read.is_error, read.result_text) == ("read", False, "# App")
    assert (edit.turn_seq, edit.tool_class, edit.is_error, edit.result_text) == (2, "edit", False, None)
    assert [c.seq for c in a.tool_calls] == [0, 1, 2]
    assert not any(t.is_subagent for t in a.turns) and all(t.is_subagent for t in b.turns)


def test_tool_only_assistant_message_still_gets_a_turn(tmp_path):
    path = _db(tmp_path / "opencode.db", [("s", None, "/w", [
        ("user", {}, [{"type": "text", "text": "go"}]),
        ("assistant", {}, [{"type": "tool", "callID": "c", "tool": "glob", "state": {"status": "completed", "input": {"pattern": "*.py"}, "output": "a.py"}}]),
    ])])
    (r,) = parse_opencode(path)
    assert [(t.role, t.text) for t in r.turns] == [("user", "go"), ("assistant", "")]
    assert (r.tool_calls[0].turn_seq, r.tool_calls[0].tool_class, r.tool_calls[0].key_arg) == (1, "search", "*.py")


def test_bad_rows_are_counted_not_fatal(tmp_path):
    path = _db(tmp_path / "opencode.db", [_main_session()])
    con = sqlite3.connect(path)
    con.execute("INSERT INTO message VALUES ('bad', 'ses_a', ?, ?, 'not json')", (T0 + 500, T0 + 500))
    con.execute("INSERT INTO part VALUES ('badp', 'ses_a-m0', 'ses_a', ?, ?, '[1]')", (T0 + 1, T0 + 1))
    con.commit()
    con.close()
    (r,) = parse_opencode(path)
    assert r.bad_lines == 2 and len(r.turns) == 3


def test_unknown_newest_migration_warns_but_parses(tmp_path):
    path = _db(tmp_path / "opencode.db", [_main_session()], migration="29990101000000_something_new")
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        (r,) = parse_opencode(path)
    assert len(r.turns) == 3
    assert any("29990101000000_something_new" in str(w.message) for w in seen)
    quiet = _db(tmp_path / "known.db", [_main_session()])
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        parse_opencode(quiet)
    assert not seen


def test_snapshot_is_opened_read_only(tmp_path):
    path = _db(tmp_path / "opencode.db", [_main_session()])
    before = path.read_bytes()
    parse_opencode(path)
    assert path.read_bytes() == before and not list(tmp_path.glob("opencode.db-*"))


def test_opencode_tool_names_are_classified():
    expect = {"bash": "shell", "edit": "edit", "write": "edit", "patch": "edit", "read": "read", "glob": "search",
              "grep": "search", "list": "search", "webfetch": "web", "task": "subagent", "todowrite": "plan",
              "todoread": "plan", "question": "ask"}
    assert {name: tool_class(name) for name in expect} == expect


def test_ingest_and_detect_pick_up_opencode(tmp_path):
    home = tmp_path / "home"
    _db(home / "oc" / "opencode.db", [_main_session(), ("ses_b", "ses_a", "/w/app", [("user", {}, [{"type": "text", "text": "Find"}])])])
    cfg = Config(machine="laptop", data_dir=tmp_path / "data", dev_roots=["/w"])
    src = SourceDef("opencode", {p: ["~/oc"] for p in ("darwin", "linux", "win32")}, ["opencode.db"], snapshot=True)
    collect(cfg, [src], home=home)
    first = ingest(cfg)
    assert (first["files"], first["sessions"], first["errors"]) == (1, 2, 0)
    con = connect(cfg)
    assert con.execute("select sid, agent from sessions order by sid").fetchall() == [
        ("opencode:laptop:ses_a", "opencode"), ("opencode:laptop:ses_b", "opencode")]
    assert con.execute("select count(*) from tool_calls where sid = 'opencode:laptop:ses_a'").fetchone()[0] == 3
    con.close()
    assert ingest(cfg)["skipped"] == 1
    run_rules(cfg)  # the detect rules run over opencode sessions without error
