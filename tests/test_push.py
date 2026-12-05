# tests/test_push.py
import hashlib
import shutil
from pathlib import Path

from agent_lore.config import Config
from agent_lore.push import push


class DirTransport:
    """A local folder standing in for the archive host."""

    def __init__(self, root: Path, corrupt: bool = False):
        self.root, self.corrupt, self.puts = root, corrupt, []

    def put(self, local, rel):
        self.puts.append(rel)
        part = self.root / (rel + ".part")
        part.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local, part)
        if self.corrupt:
            part.write_bytes(b"truncated")
        return hashlib.sha256(part.read_bytes()).hexdigest()

    def commit(self, rel):
        (self.root / (rel + ".part")).replace(self.root / rel)

    def discard(self, rel):
        (self.root / (rel + ".part")).unlink(missing_ok=True)


def _cfg(tmp_path):
    cfg = Config(machine="laptop", data_dir=tmp_path / "data", dev_roots=[])
    week = cfg.data_dir / "archive" / "laptop" / "2026-W41.tar.zst"
    week.parent.mkdir(parents=True)
    week.write_bytes(b"week 41")
    (cfg.data_dir / "archive" / "laptop" / "2026-W42.tar.zst.tmp").write_bytes(b"half-written")
    snap = cfg.data_dir / "snapshots" / "laptop-2026-09-28.tar.zst"
    snap.parent.mkdir()
    snap.write_bytes(b"snapshot")
    return cfg, week


def test_push_sends_archives_and_snapshots_then_skips_them(tmp_path):
    cfg, week = _cfg(tmp_path)
    host = DirTransport(tmp_path / "host")
    result = push(cfg, host)
    assert sorted(result.sent) == ["archive/laptop/2026-W41.tar.zst", "snapshots/laptop-2026-09-28.tar.zst"]
    assert (tmp_path / "host/archive/laptop/2026-W41.tar.zst").read_bytes() == b"week 41"
    assert not list((tmp_path / "host").rglob("*.part"))
    assert not list((tmp_path / "host").rglob("*.tmp"))
    again = push(cfg, host)
    assert (again.sent, again.unchanged) == ([], 2)
    week.write_bytes(b"week 41, rerun with more files")
    third = push(cfg, host)
    assert third.sent == ["archive/laptop/2026-W41.tar.zst"]
    assert (tmp_path / "host/archive/laptop/2026-W41.tar.zst").read_bytes() == b"week 41, rerun with more files"


def test_checksum_mismatch_is_not_recorded(tmp_path):
    cfg, _ = _cfg(tmp_path)
    bad = DirTransport(tmp_path / "host", corrupt=True)
    result = push(cfg, bad)
    assert result.sent == [] and len(result.errors) == 2
    assert not list((tmp_path / "host").rglob("*.tar.zst*"))
    good = DirTransport(tmp_path / "host")
    assert len(push(cfg, good).sent) == 2


def test_archive_host_without_target_does_nothing(tmp_path):
    cfg, _ = _cfg(tmp_path)
    assert push(cfg).sent == []
