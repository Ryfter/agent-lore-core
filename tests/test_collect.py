# tests/test_collect.py
import time
from agent_lore.config import Config
from agent_lore.sources import SourceDef
from agent_lore.collect import collect

def _cfg(tmp): return Config(machine="laptop", data_dir=tmp / "data", dev_roots=[])
SRC = SourceDef("claude_code", {p: ["~/.claude/projects"] for p in ("darwin", "linux", "win32")}, ["**/*.jsonl"])
def _mk(home, rel, text):
    p = home / ".claude/projects" / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text); return p

def test_collect_copies_then_is_idempotent(tmp_path):
    home = tmp_path / "home"; _mk(home, "proj/a.jsonl", '{"x":1}\n')
    r1 = collect(_cfg(tmp_path), [SRC], home=home); r2 = collect(_cfg(tmp_path), [SRC], home=home)
    assert (r1.copied, r2.copied, r2.unchanged) == (1, 0, 1)
    assert (tmp_path / "data/raw/laptop/claude_code/proj/a.jsonl").read_text() == '{"x":1}\n'
def test_collect_handles_dash_prefixed_dirs(tmp_path):
    home = tmp_path / "home"; _mk(home, "-Users-user-Dev-X/s.jsonl", "{}\n")
    assert collect(_cfg(tmp_path), [SRC], home=home).copied == 1
    assert (tmp_path / "data/raw/laptop/claude_code/-Users-user-Dev-X/s.jsonl").exists()
def test_collect_recopies_grown_file(tmp_path):
    home = tmp_path / "home"; p = _mk(home, "p/live.jsonl", "{}\n")
    collect(_cfg(tmp_path), [SRC], home=home); time.sleep(0.01); p.write_text("{}\n{}\n")
    assert collect(_cfg(tmp_path), [SRC], home=home).copied == 1
    assert (tmp_path / "data/raw/laptop/claude_code/p/live.jsonl").read_text() == "{}\n{}\n"
def test_raw_survives_source_deletion(tmp_path):
    home = tmp_path / "home"; p = _mk(home, "p/old.jsonl", "{}\n")
    collect(_cfg(tmp_path), [SRC], home=home); p.unlink(); collect(_cfg(tmp_path), [SRC], home=home)
    assert (tmp_path / "data/raw/laptop/claude_code/p/old.jsonl").exists()
def test_exclude_globs(tmp_path):
    home = tmp_path / "home"; _mk(home, "p/keep.jsonl", "{}\n"); _mk(home, "p/cache/skip.jsonl", "{}\n")
    src = SourceDef("claude_code", SRC.roots, ["**/*.jsonl"], ["**/cache/**"])
    assert collect(_cfg(tmp_path), [src], home=home).copied == 1


# --- SQLite snapshot mode (read-only copy, credential tables dropped) ---
import sqlite3
from pathlib import Path

SECRET = "sk-PLANTED-SECRET-0123456789"
DB_ROOTS = {p: ["~/.local/share/opencode"] for p in ("darwin", "linux", "win32")}
DB_SRC = SourceDef("opencode", DB_ROOTS, ["opencode.db"], snapshot=True, drop_tables=("credential", "account", "missing_table"))

def _mk_db(home, wal=False):
    p = home / ".local/share/opencode/opencode.db"; p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(p)
    if wal: con.execute("PRAGMA journal_mode=WAL")
    con.execute("CREATE TABLE message (id INTEGER PRIMARY KEY, body TEXT)")
    con.execute("CREATE TABLE credential (id INTEGER PRIMARY KEY, token TEXT)")
    con.execute("CREATE TABLE account (id INTEGER PRIMARY KEY, secret TEXT)")
    con.execute("INSERT INTO message (body) VALUES ('hello there')")
    con.execute("INSERT INTO credential (token) VALUES (?)", (SECRET,))
    con.execute("INSERT INTO account (secret) VALUES (?)", (SECRET,))
    con.commit()
    return p, con

def _raw(tmp_path): return tmp_path / "data/raw/laptop/opencode/opencode.db"
def _tables(path):
    con = sqlite3.connect(path)
    try: return {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    finally: con.close()

def test_snapshot_drops_credential_tables_and_secret_bytes(tmp_path):
    home = tmp_path / "home"; _mk_db(home)[1].close()
    r = collect(_cfg(tmp_path), [DB_SRC], home=home)
    assert (r.copied, r.errors) == (1, [])
    raw = _raw(tmp_path)
    assert _tables(raw) == {"message"}
    assert SECRET.encode() not in raw.read_bytes()
    assert not list(raw.parent.glob("*.tmp*")) and all(not f.stat().st_size for f in raw.parent.glob("*-wal"))
    con = sqlite3.connect(raw)
    assert con.execute("SELECT body FROM message").fetchone() == ("hello there",)
    con.close()

def test_snapshot_secret_absent_even_when_only_in_wal(tmp_path):
    home = tmp_path / "home"; p, con = _mk_db(home, wal=True)   # connection stays open: rows live in -wal
    assert p.with_name("opencode.db-wal").exists()
    collect(_cfg(tmp_path), [DB_SRC], home=home)
    con.close()
    raw = _raw(tmp_path)
    assert _tables(raw) == {"message"} and SECRET.encode() not in raw.read_bytes()
    assert not any(f.name != "opencode.db" for f in raw.parent.iterdir())

def test_snapshot_never_writes_to_source(tmp_path):
    home = tmp_path / "home"; p, con = _mk_db(home); con.close()
    before = p.read_bytes(); collect(_cfg(tmp_path), [DB_SRC], home=home)
    assert p.read_bytes() == before and "credential" in _tables(p)

def test_snapshot_skips_when_unchanged_and_recopies_on_wal_change(tmp_path):
    home = tmp_path / "home"; p, con = _mk_db(home, wal=True)
    r1 = collect(_cfg(tmp_path), [DB_SRC], home=home); r2 = collect(_cfg(tmp_path), [DB_SRC], home=home)
    assert (r1.copied, r2.copied, r2.unchanged) == (1, 0, 1)
    time.sleep(0.01); con.execute("INSERT INTO message (body) VALUES ('second')"); con.commit()  # lands in -wal only
    r3 = collect(_cfg(tmp_path), [DB_SRC], home=home); con.close()
    assert r3.copied == 1
    raw = sqlite3.connect(_raw(tmp_path))
    assert raw.execute("SELECT count(*) FROM message").fetchone() == (2,); raw.close()

def test_snapshot_touch_without_content_change_is_not_a_copy(tmp_path):
    import os
    home = tmp_path / "home"; p, con = _mk_db(home); con.close()
    collect(_cfg(tmp_path), [DB_SRC], home=home)
    raw = _raw(tmp_path); before = raw.stat().st_mtime_ns
    st = p.stat(); os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    r = collect(_cfg(tmp_path), [DB_SRC], home=home)
    assert (r.copied, r.unchanged) == (0, 1) and raw.stat().st_mtime_ns == before
    assert collect(_cfg(tmp_path), [DB_SRC], home=home).unchanged == 1   # signature was refreshed

def test_snapshot_failure_leaves_nothing_in_raw(tmp_path):
    home = tmp_path / "home"; p = home / ".local/share/opencode/opencode.db"
    p.parent.mkdir(parents=True); p.write_bytes(b"this is not a sqlite database" * 50)
    r = collect(_cfg(tmp_path), [DB_SRC], home=home)
    assert r.copied == 0 and len(r.errors) == 1
    assert not _raw(tmp_path).exists()
    assert not [f for f in _raw(tmp_path).parent.glob("*") if f.is_file()]

def test_snapshot_refuses_when_a_table_survives(tmp_path, monkeypatch):
    import agent_lore.collect as c
    home = tmp_path / "home"; _mk_db(home)[1].close()
    monkeypatch.setattr(c, "_drop_tables", lambda con, tables: None)   # simulate a drop that did nothing
    r = collect(_cfg(tmp_path), [DB_SRC], home=home)
    assert r.copied == 0 and r.errors and not _raw(tmp_path).exists()


# --- context manifest (which rules were active at collection time) ---
import json


def test_collect_writes_context_manifest_and_registers_it(tmp_path, monkeypatch):
    from agent_lore import context
    from agent_lore.archive import current_week
    from agent_lore.collect import open_state
    monkeypatch.setattr(context, "_run", lambda argv, timeout=5.0: None)  # no real git or agent CLIs
    home = tmp_path / "home"; _mk(home, "proj/a.jsonl", "{}\n")
    (home / ".claude/settings.json").write_text(json.dumps({"k": SECRET}))
    cfg = _cfg(tmp_path)
    r1 = collect(cfg, [SRC], home=home, with_context=True)
    r2 = collect(cfg, [SRC], home=home, with_context=True)
    week = current_week()
    path = tmp_path / f"data/raw/laptop/_context/{week}.json"
    assert path.exists() and SECRET not in path.read_text()
    assert (r1.copied, r1.context, r2.context) == (1, "written", "unchanged")
    con = open_state(cfg)
    rows = con.execute("select agent, rel_path, iso_week, raw_path from collected where agent = '_context'").fetchall()
    assert rows == [("_context", f"{week}.json", week, str(path))]


def test_collect_skips_context_by_default(tmp_path):
    home = tmp_path / "home"; _mk(home, "proj/a.jsonl", "{}\n")
    r = collect(_cfg(tmp_path), [SRC], home=home)
    assert r.context is None and not (tmp_path / "data/raw/laptop/_context").exists()


def test_context_failure_is_an_error_not_a_crash(tmp_path, monkeypatch):
    from agent_lore import context
    def boom(*a, **k): raise OSError("disk says no")
    monkeypatch.setattr(context, "write_manifest", boom)
    home = tmp_path / "home"; _mk(home, "proj/a.jsonl", "{}\n")
    r = collect(_cfg(tmp_path), [SRC], home=home, with_context=True)
    assert r.copied == 1 and any("context" in e for e in r.errors)
