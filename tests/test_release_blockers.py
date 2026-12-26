"""Regressions for the three blockers an outside review found before release."""
import io
import json
import os
import shutil
import tarfile
import time

import pytest
import zstandard

from agent_lore.ingest import _scrub, ingest
from agent_lore.restore import restore
from agent_lore.sources import SourceDef


def test_restore_rebuilds_the_database_after_state_is_lost(tmp_path):
    from agent_lore.archive import archive_week
    from agent_lore.collect import collect
    from agent_lore.config import Config
    from agent_lore.sources import SOURCES
    home = tmp_path / "home"
    session = home / ".claude" / "projects" / "-tmp-demo" / "00000000-0000-4000-8000-000000000001.jsonl"
    session.parent.mkdir(parents=True)
    session.write_text(json.dumps({"type": "user", "uuid": "u1", "sessionId": session.stem, "cwd": "/tmp/demo",
                                   "timestamp": "2026-12-20T10:00:00Z",
                                   "message": {"role": "user", "content": "hello"}}) + "\n")
    cfg = Config(machine="m", data_dir=tmp_path / "data", dev_roots=[])
    collect(cfg, SOURCES, home=home)
    archive_week(cfg)
    assert ingest(cfg)["sessions"] == 1

    shutil.rmtree(cfg.data_dir / "state")
    (cfg.data_dir / "lore.duckdb").unlink()
    with pytest.warns(UserWarning, match="agent-lore restore"):
        assert ingest(cfg)["errors"] == 1  # never a silent empty database
    assert restore(cfg)["registered"] == 1
    assert restore(cfg) == {"registered": 0, "unpacked": 0, "errors": []}
    assert ingest(cfg)["sessions"] == 1

    shutil.rmtree(cfg.data_dir / "state")
    shutil.rmtree(cfg.data_dir / "raw")
    (cfg.data_dir / "lore.duckdb").unlink()
    assert restore(cfg)["unpacked"] == 1  # raw lost too: the archive brings it back
    assert ingest(cfg)["sessions"] == 1


@pytest.mark.parametrize("text", [
    "Fix the login redirect. password: Zq9xWv7uTs5r",
    "use the api-key: 'Zq9xWv7uTs5r' for now",
    "the passphrase: Zq9xWv7uTs5r.",
])
def test_a_secret_typed_after_a_colon_is_redacted(text):
    assert "Zq9xWv7uTs5r" not in _scrub(text)


@pytest.mark.parametrize("text", [
    "note the password: required for every account",
    "function f(a: number, token: string): Promise<void>",
    "set the secret: whatever the vault returns",
])
def test_prose_after_a_colon_stays_readable(text):
    assert _scrub(text) == text


def _session(number, text="hello", when="2026-12-20T10:00:00Z"):
    sid = f"00000000-0000-4000-8000-{number:012d}"
    return sid, json.dumps({"type": "user", "uuid": f"u{number}", "sessionId": sid, "cwd": "/tmp/demo",
                            "timestamp": when, "message": {"role": "user", "content": text}}) + "\n"


def _collected(tmp_path, n):
    from agent_lore.collect import collect
    from agent_lore.config import Config
    from agent_lore.sources import SOURCES
    home = tmp_path / "home"
    folder = home / ".claude" / "projects" / "-tmp-demo"
    folder.mkdir(parents=True)
    for i in range(1, n + 1):
        sid, line = _session(i)
        (folder / f"{sid}.jsonl").write_text(line)
    cfg = Config(machine="m", data_dir=tmp_path / "data", dev_roots=[])
    collect(cfg, SOURCES, home=home)
    return cfg, home


def test_a_lost_ledger_never_prunes_what_is_already_loaded(tmp_path):
    from agent_lore.collect import collect
    from agent_lore.sources import SOURCES
    cfg, home = _collected(tmp_path, 3)
    assert ingest(cfg)["sessions"] == 3
    shutil.rmtree(cfg.data_dir / "state")
    for extra in sorted((home / ".claude" / "projects" / "-tmp-demo").glob("*"))[1:]:
        extra.unlink()
    collect(cfg, SOURCES, home=home)  # only one session is listed again
    with pytest.warns(UserWarning, match="agent-lore restore"):
        got = ingest(cfg)
    assert got["pruned"] == 0 and got["errors"] == 1


def test_restore_keeps_wal_files_and_skips_half_written_ones(tmp_path):
    from agent_lore.config import Config
    cfg = Config(machine="m", data_dir=tmp_path, dev_roots=[])
    folder = tmp_path / "raw" / "m" / "cursor" / "chats"
    folder.mkdir(parents=True)
    for name in ("s.db", "s.db-wal", "s.db-shm", "s.db.snapshot.tmp", "s.db.snapshot.tmp-wal", "s.db.copy-tmp"):
        (folder / name).write_bytes(b"x")
    assert restore(cfg)["registered"] == 3


def test_unpack_after_restore_keeps_the_newer_copy(tmp_path):
    from agent_lore.archive import archive_week
    from agent_lore.collect import collect
    from agent_lore.config import Config
    from agent_lore.sources import SOURCES
    from agent_lore.unpack import unpack
    cfg, home = _collected(tmp_path, 1)
    old = time.time() - 60 * 24 * 3600  # a chat written weeks before the week it was archived in
    source = next((home / ".claude").rglob("*.jsonl"))
    os.utime(source, (old, old))
    collect(cfg, SOURCES, home=home)
    packed = archive_week(cfg)
    host = Config(machine="host", data_dir=tmp_path / "host", dev_roots=[])
    dest = host.data_dir / "archive" / "m" / packed.name
    dest.parent.mkdir(parents=True)
    shutil.copy(packed, dest)
    unpack(host)
    newer = next((host.data_dir / "raw" / "m").rglob("*.jsonl"))
    newer.write_text("newer\n")  # as a later, not-yet-kept archive left it
    os.utime(newer, (old + 3600, old + 3600))
    shutil.rmtree(host.data_dir / "state")
    restore(host)
    unpack(host)
    assert newer.read_text() == "newer\n"


def test_unpack_keeps_a_copy_that_is_only_a_little_newer(tmp_path):
    from agent_lore.archive import archive_week
    from agent_lore.config import Config
    from agent_lore.unpack import unpack
    cfg, _ = _collected(tmp_path, 1)
    packed = archive_week(cfg)
    host = Config(machine="host", data_dir=tmp_path / "host", dev_roots=[])
    dest = host.data_dir / "archive" / "m" / packed.name
    dest.parent.mkdir(parents=True)
    shutil.copy(packed, dest)
    unpack(host)
    raw = next((host.data_dir / "raw" / "m").rglob("*.jsonl"))
    stamp = raw.stat().st_mtime + 0.2
    raw.write_text("two turns\n")
    os.utime(raw, (stamp, stamp))
    shutil.rmtree(host.data_dir / "state")
    restore(host)
    unpack(host)
    assert raw.read_text() == "two turns\n"


def test_rewriting_a_week_keeps_what_only_the_old_archive_holds(tmp_path):
    from agent_lore.archive import archive_week
    from agent_lore.collect import collect
    from agent_lore.sources import SOURCES
    cfg, home = _collected(tmp_path, 3)
    first = archive_week(cfg)
    shutil.rmtree(cfg.data_dir / "state")
    shutil.rmtree(cfg.data_dir / "raw")
    for old in sorted((home / ".claude" / "projects" / "-tmp-demo").glob("*"))[1:]:
        old.unlink()  # the agent's own retention
    collect(cfg, SOURCES, home=home)
    assert archive_week(cfg) == first
    (kept,) = first.parent.glob("*.kept-*")
    assert len(_members(kept)) == 2  # only what the new archive does not hold
    assert len({*_members(kept), *_members(first)}) == 3


def test_an_unreadable_old_archive_is_set_aside_not_overwritten(tmp_path):
    from agent_lore.archive import archive_week
    cfg, _ = _collected(tmp_path, 1)
    packed = archive_week(cfg)
    packed.write_bytes(b"not an archive")
    archive_week(cfg)
    (kept,) = packed.parent.glob("*.kept-*")
    assert kept.read_bytes() == b"not an archive"


@pytest.mark.parametrize("parent_on_disk", [True, False])
def test_an_incomplete_ledger_never_hands_one_sessions_id_to_another(tmp_path, parent_on_disk):
    from agent_lore.collect import open_state
    from agent_lore.db import connect
    cfg, home = _collected(tmp_path, 1)
    raw = next((cfg.data_dir / "raw").rglob("*.jsonl"))
    sid, line = _session(1, text="from the subagent")
    side = raw.parent / sid / "subagents" / "agent-a.jsonl"
    side.parent.mkdir(parents=True)
    side.write_text(line)
    restore(cfg)
    assert ingest(cfg)["sessions"] == 2
    state = open_state(cfg)
    state.execute("DELETE FROM collected WHERE raw_path = ?", [str(raw)])
    state.close()
    side.write_text(_session(1, text="the subagent said more")[1])
    if not parent_on_disk:
        raw.unlink()
    if parent_on_disk:
        with pytest.warns(UserWarning, match="agent-lore restore"):
            ingest(cfg)
    else:
        ingest(cfg)  # nothing restore could list, so nothing to warn about
    con = connect(cfg)
    try:
        assert "hello" in [r[0] for r in con.execute("SELECT text FROM turns").fetchall()]
    finally:
        con.close()


def test_restore_never_brings_back_a_half_written_snapshot(tmp_path):
    from agent_lore.archive import archive_week
    from agent_lore.config import Config
    cfg = Config(machine="m", data_dir=tmp_path, dev_roots=[])
    folder = tmp_path / "raw" / "m" / "cursor" / "chats"
    folder.mkdir(parents=True)
    names = ["s.db", "s.db.snapshot.tmp", "s.db.snapshot.tmp-journal", "notes.snapshot.tmp-2026.jsonl"]
    for name in names:
        (folder / name).write_bytes(b"x")
    assert restore(cfg)["registered"] == 2  # the database, and a chat that merely has a similar name
    packed = archive_week(cfg)
    shutil.rmtree(tmp_path / "raw")
    shutil.rmtree(tmp_path / "state")
    assert packed and restore(cfg)["unpacked"] == 2


_PLAIN = SourceDef("gemini", {p: ["~/g"] for p in ("darwin", "linux", "win32")},
                   ["conversations/*.db", "conversations/*.db-wal"])


def _database(tmp_path):
    home = tmp_path / "home"
    (home / "g" / "conversations").mkdir(parents=True)
    (home / "g" / "conversations" / "a.db").write_bytes(b"one!")
    return _collected(tmp_path / "cfg", 1)[0], home


def _members(path):
    with path.open("rb") as raw, tarfile.open(fileobj=zstandard.ZstdDecompressor().stream_reader(raw), mode="r|") as tar:
        return {m.name: tar.extractfile(m).read() for m in tar if m.isfile()}


def test_a_grown_transcript_rewrites_the_week_without_keeping_a_copy(tmp_path):
    from agent_lore.archive import archive_week
    from agent_lore.collect import collect
    from agent_lore.sources import SOURCES
    cfg, home = _collected(tmp_path, 1)
    packed = archive_week(cfg)
    source = next((home / ".claude").rglob("*.jsonl"))
    source.write_text(source.read_text() + _session(1, text="and more")[1])
    collect(cfg, SOURCES, home=home)
    archive_week(cfg)
    assert not list(packed.parent.glob("*.kept-*"))


def test_an_older_raw_copy_never_replaces_the_only_archived_newer_one(tmp_path):
    from agent_lore.archive import archive_week
    cfg, _ = _collected(tmp_path, 1)
    raw = next((cfg.data_dir / "raw").rglob("*.jsonl"))
    early = raw.read_bytes()
    raw.write_bytes(early + early)  # the newer version, which only the archive will keep
    shutil.rmtree(cfg.data_dir / "state")
    restore(cfg)
    packed = archive_week(cfg)
    raw.write_bytes(early)  # an old backup of raw/ put back after a disk failure
    os.utime(raw, (time.time() - 3600,) * 2)
    shutil.rmtree(cfg.data_dir / "state")
    restore(cfg)
    archive_week(cfg)
    (kept,) = packed.parent.glob("*.kept-*")
    assert early + early in _members(kept).values()


def test_a_wal_the_source_no_longer_has_is_emptied(tmp_path):
    from agent_lore.collect import collect
    from agent_lore.config import Config
    from agent_lore.sources import SOURCES
    home = tmp_path / "home"
    chat = home / ".cursor" / "chats" / "a" / "b"
    chat.mkdir(parents=True)
    (chat / "store.db").write_bytes(b"one")
    (chat / "store.db-wal").write_bytes(b"old writes")
    cfg = Config(machine="m", data_dir=tmp_path / "data", dev_roots=[])
    collect(cfg, SOURCES, home=home)
    (chat / "store.db-wal").unlink()
    (chat / "store.db").write_bytes(b"one and two")
    collect(cfg, SOURCES, home=home)
    assert next((cfg.data_dir / "raw").rglob("store.db-wal")).read_bytes() == b""


def test_unpack_keeps_a_newer_file_the_ledger_has_forgotten(tmp_path):
    from agent_lore.archive import archive_week
    from agent_lore.config import Config
    from agent_lore.unpack import unpack
    cfg, _ = _collected(tmp_path, 1)
    packed = archive_week(cfg)
    host = Config(machine="host", data_dir=tmp_path / "host", dev_roots=[])
    dest = host.data_dir / "archive" / "m" / packed.name
    dest.parent.mkdir(parents=True)
    shutil.copy(packed, dest)
    unpack(host)
    raw = next((host.data_dir / "raw" / "m").rglob("*.jsonl"))
    raw.write_text("newer\n")
    shutil.rmtree(host.data_dir / "state")  # and no restore before the scheduled unpack
    unpack(host)
    assert raw.read_text() == "newer\n"


def test_a_missing_parent_is_not_replaced_by_its_subagent(tmp_path):
    from agent_lore.db import connect
    cfg, _ = _collected(tmp_path, 1)
    raw = next((cfg.data_dir / "raw").rglob("*.jsonl"))
    sid, line = _session(1, text="from the subagent")
    side = raw.parent / sid / "subagents" / "agent-a.jsonl"
    side.parent.mkdir(parents=True)
    side.write_text(line)
    restore(cfg)
    assert ingest(cfg)["sessions"] == 2
    raw.unlink()  # still listed, but gone
    side.write_text(_session(1, text="the subagent said more")[1])
    ingest(cfg)
    con = connect(cfg)
    try:
        assert "hello" in [r[0] for r in con.execute("SELECT text FROM turns").fetchall()]
    finally:
        con.close()


def test_a_clean_database_copy_carries_an_empty_wal_to_the_archive_host(tmp_path):
    from agent_lore.collect import collect, open_state
    cfg, home = _database(tmp_path)
    collect(cfg, [_PLAIN], home=home)
    wal = cfg.data_dir / "raw" / cfg.machine / "gemini" / "conversations" / "a.db-wal"
    assert wal.is_file() and not wal.stat().st_size
    wal.write_bytes(b"stale")  # brought back by a restore from an older archive
    collect(cfg, [_PLAIN], home=home)
    assert not wal.stat().st_size


def test_a_failed_database_copy_leaves_the_old_wal_alone(tmp_path, monkeypatch):
    import agent_lore.collect as module
    cfg, home = _database(tmp_path)
    module.collect(cfg, [_PLAIN], home=home)
    wal = cfg.data_dir / "raw" / cfg.machine / "gemini" / "conversations" / "a.db-wal"
    wal.write_bytes(b"committed rows")
    (home / "g" / "conversations" / "a.db").write_bytes(b"changed and longer")

    def full(*args):
        raise OSError("disk full")
    monkeypatch.setattr(module, "_copy", full)
    assert module.collect(cfg, [_PLAIN], home=home).errors
    assert wal.read_bytes() == b"committed rows"


def test_a_changed_database_keeps_its_old_version(tmp_path):
    from agent_lore.archive import archive_week
    from agent_lore.collect import collect
    cfg, home = _database(tmp_path)
    collect(cfg, [_PLAIN], home=home)
    packed = archive_week(cfg)
    (home / "g" / "conversations" / "a.db").write_bytes(b"two!")  # same length, a chat less
    collect(cfg, [_PLAIN], home=home)
    archive_week(cfg)
    (kept,) = packed.parent.glob("*.kept-*")
    assert b"one!" in _members(kept).values()


def test_unpack_never_cuts_a_transcript_to_its_own_beginning(tmp_path):
    from agent_lore.unpack import _write
    dest = tmp_path / "a.jsonl"
    dest.write_bytes(b"one\ntwo\n")
    assert _write(io.BytesIO(b"one\n"), dest, dest.stat().st_mtime + 100) is None
    assert _write(io.BytesIO(b"other\n"), dest, dest.stat().st_mtime) is None  # a tie keeps the longer one
    assert dest.read_bytes() == b"one\ntwo\n"
    assert _write(io.BytesIO(b"other\n"), dest, dest.stat().st_mtime + 100)


def test_an_older_copy_of_a_transcript_never_removes_stored_turns(tmp_path):
    from agent_lore.db import connect
    cfg, _ = _collected(tmp_path, 1)
    raw = next((cfg.data_dir / "raw").rglob("*.jsonl"))
    early = raw.read_text()
    raw.write_text(early + _session(1, text="and more", when="2026-12-20T11:00:00Z")[1].replace('"u1"', '"u9"'))
    ingest(cfg)
    raw.write_text(early)  # recovered from an older archive
    with pytest.warns(UserWarning, match="stored turns are kept"):
        ingest(cfg)
    con = connect(cfg)
    try:
        assert con.execute("SELECT count(*) FROM turns").fetchone() == (2,)
        con.execute("UPDATE files SET parser_version = parser_version - 1")  # a later parser must not drop them either
    finally:
        con.close()
    with pytest.warns(UserWarning, match="stored turns are kept"):
        ingest(cfg)
    con = connect(cfg)
    try:
        assert con.execute("SELECT count(*) FROM turns").fetchone() == (2,)
    finally:
        con.close()
