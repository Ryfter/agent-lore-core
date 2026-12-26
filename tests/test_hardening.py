"""Regression tests for the adversarial review: untrusted input must stay inside its folder, secrets must not survive."""
import json
import subprocess
import sys

import pytest

from agent_lore import inbox, review
from agent_lore.config import Config, load
from agent_lore.inbox import Repo, receive
from agent_lore.push import SshTransport
from agent_lore.scrub import scrub
from agent_lore.sources import SourceDef, discover


@pytest.mark.parametrize("secret", [
    '{"api_token":"abcdefgh12345678"}',
    '{\\"password\\": \\"abcdefgh12345678\\"}',
    "postgres://app:abcdefgh12345678@example.com/x",
    "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abcdefgh12345678",
    "ASIA" + "ABCDEFGHIJKLMNOP",  # split so secret scanners do not flag a made-up key
    "glpat-" + "a" * 20,
    "npm_" + "a" * 36,
    "export OPENAI_API_KEY=abcdefgh12345678",
    "  DATABASE_PASSWORD: abcdefgh12345678",
    'PASSWORD="my abcdefgh12345678 phrase"',
    "Authorization: Basic abcdefgh12345678",
    "sk_live_" + "a" * 24,
    "xai-" + "a" * 40,
])
def test_more_secret_shapes_are_redacted(secret):
    out = scrub(secret).text
    assert "[REDACTED]" in out
    assert "abcdefgh12345678" not in out


def test_ordinary_urls_and_json_are_left_alone():
    text = '{"max_tokens": 2000, "url": "http://localhost:1234/v1", "tokens_in": 12345678}'
    assert scrub(text).text == text


@pytest.mark.parametrize("name", ["snapshots/../../victim", "/etc/passwd", "a//b", "./a", "..", ""])
def test_inbox_rejects_unsafe_names(name):
    assert not inbox._plain(name)


def test_inbox_manifest_cannot_write_outside_the_data_folder(tmp_path):
    remote = tmp_path / "inbox.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(remote)], check=True)
    seed = Repo(str(remote), tmp_path / "seed")
    seed.sync()
    (seed.path / "evil").mkdir(parents=True, exist_ok=True)
    (seed.path / "evil" / "payload").write_bytes(b"x")
    (seed.path / "evil" / "x.manifest.json").write_text(json.dumps(
        {"machine": "evil", "rel": "snapshots/../../victim", "sha256": "0", "size": 1, "parts": ["payload"]}))
    seed.commit_and_push("evil")
    cfg = Config(machine="host", data_dir=tmp_path / "data" / "inner", dev_roots=[], inbox_repo=str(remote))
    got = receive(cfg)
    assert got.received == [] and got.errors
    assert not (tmp_path / "data" / "victim").exists() and not (tmp_path / "victim").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges on Windows")
def test_collection_does_not_follow_links_out_of_the_source(tmp_path):
    base = tmp_path / "home" / ".x"
    base.mkdir(parents=True)
    (tmp_path / "id_rsa").write_text("private")
    (base / "real.jsonl").write_text("{}")
    (base / "leak.jsonl").symlink_to(tmp_path / "id_rsa")
    src = SourceDef(agent="x", roots={sys.platform: [str(base)]}, include=("*.jsonl",), exclude=())
    assert [p.name for p, _ in discover(src, home=tmp_path / "home")] == ["real.jsonl"]


@pytest.mark.parametrize("rel", ["/etc/passwd", "../x", ".git/hooks/pre-commit", "a/../../x", ""])
def test_proposal_target_must_stay_inside_the_repo(tmp_path, rel):
    with pytest.raises(SystemExit):
        review._inside(tmp_path, rel)


def test_proposal_target_inside_the_repo_is_allowed(tmp_path):
    assert review._inside(tmp_path, "rules/a.md") == tmp_path / "rules/a.md"


@pytest.mark.parametrize("host,base", [("h", ""), ("h", "x'; calc; '"), ("-oProxyCommand=x", "D:/a")])
def test_ssh_transport_rejects_unsafe_settings(host, base):
    with pytest.raises(ValueError):
        SshTransport(host, base)


def test_dev_roots_expand_the_home_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    p = tmp_path / "c.toml"
    p.write_text('machine = "m"\ndev_roots = ["~/dev"]\n')
    assert load(p).dev_roots[0].startswith(str(tmp_path))


def test_a_file_collected_last_week_but_never_archived_goes_into_this_weeks_archive(tmp_path):
    from agent_lore.archive import archive_week
    from agent_lore.collect import collect, open_state
    from tests.test_collect import SRC, _mk
    home = tmp_path / "home"
    cfg = Config(machine="m", data_dir=tmp_path / "data", dev_roots=[])
    _mk(home, "p/a.jsonl", "{}\n")
    collect(cfg, [SRC], home=home)
    con = open_state(cfg)
    con.execute("UPDATE collected SET iso_week = '2000-W01'")  # as if the week rolled over before `archive` ran
    con.close()
    assert archive_week(cfg) is not None
    _mk(home, "p/b.jsonl", "{}\n")
    collect(cfg, [SRC], home=home)
    assert archive_week(cfg) is not None  # a rerun in the same week keeps both files


def test_review_show_prints_control_characters_instead_of_obeying_them():
    assert review._printable("ok\x1b[8mhidden\r\n") == "ok\\u001b[8mhidden\\u000d\n"


def test_proposal_ids_cannot_be_paths(tmp_path):
    from agent_lore import proposals
    with pytest.raises(ValueError):
        proposals.save(Config(machine="m", data_dir=tmp_path, dev_roots=[]), {"id": "../../evil"})


def _cursor_source(folder):
    return SourceDef(agent="cursor", roots={sys.platform: [str(folder)]}, include=["state.vscdb"], snapshot=True,
                     require_table="cursorDiskKV", drop_tables=("ItemTable",))


def _db(path, *tables):
    import sqlite3
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    for table in tables:
        con.execute(f"CREATE TABLE {table} (key TEXT, value TEXT)")
    con.commit()
    con.close()


def _tables(path):
    import sqlite3
    con = sqlite3.connect(path)
    try:
        return {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    finally:
        con.close()


def test_an_unsanitized_copy_from_an_older_version_is_replaced_and_its_wal_blanked(tmp_path):
    import shutil
    from agent_lore.collect import collect, open_state
    src = tmp_path / "app"
    _db(src / "state.vscdb", "cursorDiskKV", "ItemTable")
    cfg = Config(machine="m", data_dir=tmp_path / "data", dev_roots=[])
    collect(cfg, [_cursor_source(src)])
    raw = cfg.data_dir / "raw/m/cursor/state.vscdb"
    shutil.copy(src / "state.vscdb", raw)               # what the old plain copy left behind
    raw.with_name("state.vscdb-wal").write_bytes(b"old")  # a sidecar the ledger never heard of
    con = open_state(cfg)
    con.execute("DELETE FROM sanitized")
    con.close()
    collect(cfg, [_cursor_source(src)])                   # source unchanged
    assert _tables(raw) == {"cursorDiskKV"}
    assert raw.with_name("state.vscdb-wal").read_bytes() == b""
    con = open_state(cfg)
    assert con.execute("SELECT count(*) FROM collected WHERE rel_path = 'state.vscdb-wal'").fetchone()[0] == 1
    con.close()


def test_a_database_without_the_chat_table_is_left_alone(tmp_path):
    from agent_lore.collect import collect
    src = tmp_path / "app"
    _db(src / "state.vscdb", "ItemTable")
    cfg = Config(machine="m", data_dir=tmp_path / "data", dev_roots=[])
    got = collect(cfg, [_cursor_source(src)])
    assert not got.errors and not (cfg.data_dir / "raw/m/cursor/state.vscdb").exists()


def test_upgrade_does_not_mark_a_newer_copy_as_archived(tmp_path):
    import os
    from agent_lore.archive import archive_week
    from agent_lore.collect import collect, open_state
    from tests.test_collect import SRC, _mk
    home = tmp_path / "home"
    cfg = Config(machine="m", data_dir=tmp_path / "data", dev_roots=[])
    _mk(home, "p/a.jsonl", "{}\n")
    collect(cfg, [SRC], home=home)
    old = archive_week(cfg, "2000-W01") or cfg.data_dir / "archive/m/2000-W01.tar.zst"
    old.parent.mkdir(parents=True, exist_ok=True)
    old.write_bytes(b"older archive")
    os.utime(old, (0, 0))                                 # written before the copy
    con = open_state(cfg)
    con.execute("UPDATE collected SET iso_week = '2000-W01'")
    con.execute("DROP TABLE IF EXISTS archived")
    con.close()
    assert archive_week(cfg) is not None


@pytest.mark.parametrize("machine", ["../x", "/abs", "..", "a/b", ""])
def test_machine_name_must_be_plain(tmp_path, machine):
    p = tmp_path / "c.toml"
    p.write_text(f'machine = "{machine}"\n')
    with pytest.raises(ValueError):
        load(p)


def test_stored_text_is_rescrubbed_when_the_patterns_change(tmp_path):
    from pathlib import Path
    from agent_lore.collect import collect
    from agent_lore.db import connect
    from agent_lore.ingest import ingest
    from tests.test_collect import SRC, _mk
    home = tmp_path / "home"
    cfg = Config(machine="m", data_dir=tmp_path / "data", dev_roots=[])
    fixture = Path(__file__).parent / "fixtures/claude_code/basic.jsonl"
    _mk(home, "p/s.jsonl", fixture.read_text(encoding="utf-8"))
    collect(cfg, [SRC], home=home)
    ingest(cfg)
    assert ingest(cfg)["skipped"] == 1
    con = connect(cfg)
    con.execute("UPDATE files SET scrub_version = NULL")  # as stored by an older version
    con.close()
    again = ingest(cfg)
    assert again["skipped"] == 0 and again["sessions"] == 1


def test_rows_that_cannot_be_reread_are_cleaned_not_dropped(tmp_path, monkeypatch):
    from pathlib import Path
    from agent_lore import ingest as ing
    from agent_lore.collect import collect
    from agent_lore.db import connect
    from tests.test_collect import SRC, _mk
    home = tmp_path / "home"
    cfg = Config(machine="m", data_dir=tmp_path / "data", dev_roots=[])
    _mk(home, "p/s.jsonl", (Path(__file__).parent / "fixtures/claude_code/basic.jsonl").read_text(encoding="utf-8"))
    collect(cfg, [SRC], home=home)
    ing.ingest(cfg)
    con = connect(cfg)
    con.execute("UPDATE files SET scrub_version = NULL")
    total = con.execute("SELECT count(*) FROM turns").fetchone()[0]
    con.execute("UPDATE turns SET text = 'DB_PASSWORD=hunter2hunter2'")  # as an older pattern set left it
    con.close()

    def boom(path):
        raise ValueError("unreadable")

    monkeypatch.setitem(ing.PARSERS, "claude_code", boom)
    assert ing.ingest(cfg)["errors"] == 1
    con = connect(cfg)
    assert con.execute("SELECT count(*) FROM turns").fetchone()[0] == total > 0
    assert con.execute("SELECT count(*) FROM turns WHERE text LIKE '%hunter2%'").fetchone()[0] == 0
    raw = Path(con.execute("SELECT raw_path FROM files").fetchone()[0])
    con.execute("UPDATE turns SET text = 'DB_PASSWORD=hunter2hunter2'")
    con.close()
    raw.unlink()  # the database is now the only copy
    ing.ingest(cfg)
    con = connect(cfg)
    assert con.execute("SELECT count(*) FROM turns").fetchone()[0] == total
    assert con.execute("SELECT count(*) FROM turns WHERE text LIKE '%hunter2%'").fetchone()[0] == 0
    con.close()
