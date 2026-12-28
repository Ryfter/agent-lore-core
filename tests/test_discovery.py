"""Every audited store is backed up (chat tables only), and a weekly scan reports chat files nothing collects."""
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

from agent_lore import context, discovery, report
from agent_lore.archive import current_week
from agent_lore.collect import collect
from agent_lore.config import Config
from agent_lore.ingest import ingest
from agent_lore.sources import SOURCES

CHAT = '{"role":"user","content":"hello"}\n'
FILES = {
    "perplexity": [".perplexity/computer/runtime/prod/transcripts/t1.jsonl", ".perplexity/computer/runtime/prod/tasks.jsonl"],
    "lmstudio": [".lmstudio/conversations/1.conversation.json"],
    "prompt_history": [".claude/history.jsonl", ".codex/history.jsonl"],
}
SECRET_FILES = [".perplexity/computer/runtime/prod/accounts/a.json", ".lmstudio/credentials.json"]


def _file(home, rel, text=CHAT):
    path = home / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _db(home, rel, **tables):
    path = home / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as con:
        for name, value in tables.items():
            con.execute(f"CREATE TABLE {name} (v TEXT)")
            con.execute(f"INSERT INTO {name} VALUES (?)", [value])
        con.commit()
    return path


def _cfg(tmp_path):
    return Config(machine="host", data_dir=tmp_path / "data", dev_roots=[])


def _tables(path):
    with closing(sqlite3.connect(path)) as con:
        return {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def test_audited_files_are_backed_up_without_sign_ins(tmp_path):
    home, cfg = tmp_path / "home", _cfg(tmp_path)
    for rel in [p for paths in FILES.values() for p in paths] + SECRET_FILES:
        _file(home, rel)

    result = collect(cfg, SOURCES, home=home)

    assert not result.errors and result.copied == sum(map(len, FILES.values()))
    raw = cfg.data_dir / "raw" / "host"
    assert not list(raw.rglob("a.json")) and not list(raw.rglob("credentials.json"))
    assert ingest(cfg)["errors"] == 0


def test_a_database_keeps_only_its_chat_tables(tmp_path):
    home, cfg = tmp_path / "home", _cfg(tmp_path)
    _db(home, ".t3/userdata/statev2.sqlite", orchestration_v2_projection_messages="hi",
        auth_sessions="token", something_new="unknown")
    _db(home, ".unsloth/studio/studio.db", chat_messages="hi", app_settings="api key")
    with closing(sqlite3.connect(home / ".t3/userdata/statev2.sqlite")) as con:
        con.execute("CREATE VIRTUAL TABLE search USING fts5(text)")
        con.commit()

    result = collect(cfg, SOURCES, home=home)

    assert not result.errors, result.errors
    raw = cfg.data_dir / "raw" / "host"
    t3, = raw.rglob("statev2.sqlite")
    studio, = raw.rglob("studio.db")
    assert _tables(t3) == {"orchestration_v2_projection_messages"}
    assert _tables(studio) == {"chat_messages"}
    assert b"token" not in t3.read_bytes() and b"api key" not in studio.read_bytes()


def test_lm_studio_chats_follow_a_moved_folder(tmp_path):
    home, cfg = tmp_path / "home", _cfg(tmp_path)
    _file(tmp_path, "elsewhere/conversations/2.conversation.json")
    _file(home, ".lmstudio-home-pointer", str(tmp_path / "elsewhere"))

    assert collect(cfg, SOURCES, home=home).copied == 1


def test_scan_reports_unknown_chat_stores_and_nothing_else(tmp_path):
    home = tmp_path / "home"
    _file(home, ".newtool/projects/a/1234.jsonl")
    _db(home, ".othertool/store.db", messages="hi")
    _file(home, ".claude/projects/p/s.jsonl")          # already collected
    _file(home, ".quiet/events.jsonl", '{"event":"tick"}\n')   # not a chat
    _db(home, ".quiet/cache.db", settings="x")
    _file(home, ".newtool/node_modules/x/y.jsonl")
    _db(home, ".config/infinitary/work/standby/copy/firstmate.db", messages="a standby copy")

    _db(home, ".config/Omi/" + "users/u1/omi.db", messages="real-life talk, left alone on purpose")

    found = discovery.scan(home)

    assert [(f["folder"], f["files"]) for f in found] == [(".newtool/projects", 1), (".othertool", 1)]


def test_the_weekly_manifest_scans_once_and_the_report_lists_it(tmp_path, monkeypatch):
    home, cfg = tmp_path / "home", _cfg(tmp_path)
    _file(home, ".newtool/projects/a/1234.jsonl")
    calls = []
    real = discovery.scan
    monkeypatch.setattr(discovery, "scan", lambda *a, **kw: calls.append(1) or real(*a, **kw))
    for _ in range(2):
        context.write_manifest(cfg, current_week(), home=home, run=lambda *a, **kw: None)
    assert len(calls) == 1

    collect(cfg, [], home=home, with_context=True)
    ingest(cfg)
    text = report.write(cfg, now=datetime.now(timezone.utc)).read_text(encoding="utf-8")

    assert "not being collected" in text.lower() and ".newtool/projects" in text
    assert "hello" not in text


def _rows(path, *values):
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as con:
        con.execute("CREATE TABLE IF NOT EXISTS orchestration_v2_projection_messages (v TEXT)")
        con.execute("DELETE FROM orchestration_v2_projection_messages")
        con.executemany("INSERT INTO orchestration_v2_projection_messages VALUES (?)", [[v] for v in values])
        con.commit()


def test_a_chat_database_that_only_grew_leaves_no_extra_archive_copy(tmp_path):
    from agent_lore.archive import archive_week

    home, cfg = tmp_path / "home", _cfg(tmp_path)
    db = home / ".t3/userdata/statev2.sqlite"
    folder = cfg.data_dir / "archive" / "host"
    for values in (("a",), ("a-edited", "b")):
        _rows(db, *values)
        assert not collect(cfg, SOURCES, home=home).errors
        archive_week(cfg)
    assert not list(folder.glob("*.kept-*"))

    _rows(db, "only one left")  # rows disappeared: the older archive copy is the only full one
    collect(cfg, SOURCES, home=home)
    archive_week(cfg)
    assert len(list(folder.glob("*.kept-*"))) == 1


def test_cursor_sdk_stores_are_backed_up_without_being_parsed(tmp_path):
    home, cfg = tmp_path / "home", _cfg(tmp_path)
    _db(home, ".cursor/projects/p/sdk-agent-store/h/agents/a/store.db", blobs="x", meta="y")

    assert collect(cfg, SOURCES, home=home).copied == 1
    assert ingest(cfg)["errors"] == 0


def test_stores_the_first_weekly_scan_found_are_collected(tmp_path):
    home, cfg = tmp_path / "home", _cfg(tmp_path)
    account = "infinitary/work/accounts/google-antigravity/a1/" + "home"  # the account's own folder, not a user's
    history = f"{account}/.gemini/antigravity-cli/history.jsonl"
    for rel in (".strata/data/chats/s_1.json", ".strata/data/agent/" + "home/sessions/a/b/s.zstd",
                ".grok/agent-host-daemon/projects/p/agent-transcripts/i/i.jsonl",
                f"Library/Application Support/{history}", f"AppData/Roaming/{history}", f".config/{history}"):
        _file(home, rel)
    _file(home, ".strata/data/agent/settings/web/p.yaml", "api_key: x")
    for base in ("Library/Application Support", "AppData/Roaming", ".config"):
        _db(home, f"{base}/anythingllm-desktop/storage/anythingllm.db", workspace_chats="hi", system_settings="key")

    result = collect(cfg, SOURCES, home=home)

    raw = cfg.data_dir / "raw" / "host"
    assert not result.errors and result.copied == 5  # this platform's app-data copy of the two app stores
    assert not list(raw.rglob("p.yaml"))
    store, = raw.rglob("anythingllm.db")
    assert _tables(store) == {"workspace_chats"}
    assert discovery.scan(home / "nothing-here") == []


def test_an_unreadable_folder_link_does_not_lose_the_manifest(tmp_path, monkeypatch):
    from pathlib import Path

    real = Path.is_dir

    def blocked(self, *args, **kwargs):
        if self.name == "rules":
            raise OSError("[WinError 448] untrusted mount point")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "is_dir", blocked)

    path, wrote = context.write_manifest(_cfg(tmp_path), "2026-W52", home=tmp_path, run=lambda *a, **kw: None)

    assert wrote and path.is_file()
