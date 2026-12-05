# tests/test_unpack.py
import io
import shutil
import tarfile

import zstandard

from agent_lore.archive import archive_week
from agent_lore.collect import collect, open_state
from agent_lore.config import Config
from agent_lore.db import connect
from agent_lore.ingest import ingest
from agent_lore.unpack import unpack
from tests.test_collect import SRC, _mk
from tests.test_ingest import FX


def _tar(path, members):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size, info.mtime = len(data), 1_700_000_000
            tar.addfile(info, io.BytesIO(data))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(zstandard.ZstdCompressor().compress(buf.getvalue()))


def _host(tmp_path):
    return Config(machine="archive-host", data_dir=tmp_path / "host", dev_roots=["D:/dev", "/Users/user/Dev"])


def test_mac_archive_is_unpacked_and_ingested_as_its_own_machine(tmp_path):
    home = tmp_path / "home"
    _mk(home, "-Users-user-Dev-ProjectA/S1.jsonl", (FX / "claude_code/basic.jsonl").read_text())
    mac = Config(machine="laptop", data_dir=tmp_path / "mac", dev_roots=["/Users/user/Dev"])
    collect(mac, [SRC], home=home)
    archive = archive_week(mac)
    host = _host(tmp_path)
    inbox = host.data_dir / "archive/laptop"
    inbox.mkdir(parents=True)
    shutil.copy(archive, inbox / archive.name)
    first = unpack(host)
    assert (first.files, first.errors) == (1, [])
    raw = host.data_dir / "raw/laptop/claude_code/-Users-user-Dev-ProjectA/S1.jsonl"
    assert raw.read_text() == (FX / "claude_code/basic.jsonl").read_text()
    assert unpack(host).unchanged == 1
    assert ingest(host)["sessions"] == 1
    con = connect(host)
    assert con.execute("select sid, machine, project from sessions").fetchone() == (
        "claude_code:laptop:S1", "laptop", "ProjectA")


def test_late_old_week_does_not_overwrite_newer_copy(tmp_path):
    host = _host(tmp_path)
    _tar(host.data_dir / "archive/laptop/2026-W41.tar.zst", {"codex/a.jsonl": b"new"})
    unpack(host)
    _tar(host.data_dir / "archive/laptop/2026-W40.tar.zst", {"codex/a.jsonl": b"old", "codex/b.jsonl": b"b"})
    result = unpack(host)
    assert (result.files, result.older) == (1, 1)
    assert (host.data_dir / "raw/laptop/codex/a.jsonl").read_bytes() == b"new"
    con = open_state(host)
    assert con.execute("select rel_path, iso_week from collected order by 1").fetchall() == [
        ("a.jsonl", "2026-W41"), ("b.jsonl", "2026-W40")]


def test_unsafe_members_are_refused_and_archive_retried(tmp_path):
    host = _host(tmp_path)
    _tar(host.data_dir / "archive/laptop/2026-W41.tar.zst", {"codex/../../evil": b"x", "codex/ok.jsonl": b"ok"})
    result = unpack(host)
    assert result.files == 1 and len(result.errors) == 1 and result.archives == []
    assert not (tmp_path / "evil").exists() and not (host.data_dir / "raw/evil").exists()
    assert unpack(host).unchanged == 0  # not recorded, so it is tried again


def test_host_own_archives_are_skipped(tmp_path):
    host = _host(tmp_path)
    _tar(host.data_dir / "archive/archive-host/2026-W41.tar.zst", {"codex/a.jsonl": b"x"})
    assert unpack(host).files == 0


def test_context_manifest_rides_archive_and_unpack(tmp_path):
    host = _host(tmp_path)
    _tar(host.data_dir / "archive/laptop/2026-W45.tar.zst", {"_context/2026-W45.json": b'{"schema":1}'})
    assert unpack(host).files == 1
    assert (host.data_dir / "raw/laptop/_context/2026-W45.json").read_bytes() == b'{"schema":1}'
    con = open_state(host)
    assert con.execute("select agent, rel_path from collected").fetchall() == [("_context", "2026-W45.json")]
