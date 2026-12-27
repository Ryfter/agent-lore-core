"""The archive host fetches a producer's weekly archives, for a producer that must not log in to the host."""
import hashlib
import io
import subprocess
import tarfile

import zstandard

from agent_lore.config import Config, load
from agent_lore.pull import Source, pull


def _archive(path, **members):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh, zstandard.ZstdCompressor().stream_writer(fh, closefd=False) as zw:
        with tarfile.open(fileobj=zw, mode="w|") as tar:
            for name, data in members.items():
                info = tarfile.TarInfo(name.replace("_", "/", 1) + ".jsonl")
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    return path


class Remote:
    """A producer's data folder on local disk."""

    def __init__(self, root, offline=False, corrupt=False):
        self.root, self.offline, self.corrupt, self.fetched = root, offline, corrupt, []

    def listing(self, source):
        if self.offline:
            raise ConnectionError("connect to host timed out")
        folder = self.root / "archive" / source.machine
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.glob("*.tar.zst")}

    def get(self, source, name, dest):
        self.fetched.append(name)
        data = (self.root / "archive" / source.machine / name).read_bytes()
        dest.write_bytes(data[:-1] if self.corrupt else data)


def _cfg(tmp_path):
    return Config(machine="host", data_dir=tmp_path / "host", dev_roots=[],
                  pull_from=({"host": "me@work", "dir": "C:/data", "machine": "work"},))


def _theirs(tmp_path):
    return tmp_path / "work" / "archive" / "work"


def _mine(tmp_path):
    return tmp_path / "host" / "archive" / "work"


def test_fetches_new_archives_once(tmp_path):
    _archive(_theirs(tmp_path) / "2026-W52.tar.zst", claude_a=b"one\n")
    remote = Remote(tmp_path / "work")

    first = pull(_cfg(tmp_path), remote)
    second = pull(_cfg(tmp_path), remote)

    assert first.received == ["archive/work/2026-W52.tar.zst"] and not first.errors
    assert second.received == [] and second.unchanged == 1
    assert remote.fetched == ["2026-W52.tar.zst"]
    assert (_mine(tmp_path) / "2026-W52.tar.zst").read_bytes() == (_theirs(tmp_path) / "2026-W52.tar.zst").read_bytes()


def test_bad_copy_leaves_the_old_archive(tmp_path):
    old = _archive(_mine(tmp_path) / "2026-W52.tar.zst", claude_a=b"one\n")
    before = old.read_bytes()
    _archive(_theirs(tmp_path) / "2026-W52.tar.zst", claude_a=b"one\ntwo\n")

    result = pull(_cfg(tmp_path), Remote(tmp_path / "work", corrupt=True))

    assert result.received == [] and "checksum" in result.errors[0]
    assert old.read_bytes() == before
    assert [p.name for p in _mine(tmp_path).iterdir()] == ["2026-W52.tar.zst"]


def test_keeps_what_a_replacement_would_lose(tmp_path):
    _archive(_mine(tmp_path) / "2026-W52.tar.zst", claude_a=b"one\n", claude_b=b"gone\n")
    _archive(_theirs(tmp_path) / "2026-W52.tar.zst", claude_a=b"one\n")

    pull(_cfg(tmp_path), Remote(tmp_path / "work"))

    assert len(list(_mine(tmp_path).glob("2026-W52.tar.zst.kept-*"))) == 1


def test_a_producer_that_is_off_is_not_an_error(tmp_path):
    result = pull(_cfg(tmp_path), Remote(tmp_path / "work", offline=True))

    assert result.offline == ["work"] and not result.errors


def test_nothing_configured_does_nothing(tmp_path):
    cfg = Config(machine="host", data_dir=tmp_path / "host", dev_roots=[])

    assert pull(cfg).received == []


def test_refuses_names_and_sources_that_could_escape(tmp_path):
    class Hostile(Remote):
        def listing(self, source):
            return {"../x.tar.zst": "0" * 64, "a'b.tar.zst": "0" * 64}

    result = pull(_cfg(tmp_path), Hostile(tmp_path / "work"))
    assert len(result.errors) == 2 and not (tmp_path / "host" / "archive" / "x.tar.zst").exists()

    for bad in ({"host": "-oProxyCommand=x", "dir": "C:/d", "machine": "work"},
                {"host": "me@work", "dir": "C:/d'; calc", "machine": "work"},
                {"host": "me@work", "dir": "C:/d", "machine": ".."},
                {"host": "me@work", "dir": "C:/d", "machine": "host"}):
        cfg = Config(machine="host", data_dir=tmp_path / "host", dev_roots=[], pull_from=(bad,))
        assert pull(cfg, Remote(tmp_path / "work")).errors, bad


def test_ssh_refusal_is_an_error_but_a_timeout_is_offline(monkeypatch):
    from agent_lore.pull import SshRemote

    def failing(stderr):
        def run(args, **kwargs):
            raise subprocess.CalledProcessError(255, args, "", stderr)
        return run

    source = Source("me@work", "C:/data", "work")
    monkeypatch.setattr(subprocess, "run", failing("ssh: connect to host work port 22: Operation timed out"))
    try:
        SshRemote().listing(source)
    except ConnectionError:
        pass
    else:
        raise AssertionError("expected ConnectionError")
    monkeypatch.setattr(subprocess, "run", failing("me@work: Permission denied (publickey)."))
    try:
        SshRemote().listing(source)
    except subprocess.CalledProcessError:
        pass


def test_config_reads_pull_from(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('machine = "host"\n[[pull_from]]\nhost = "me@work"\ndir = "C:/data"\nmachine = "work"\n')

    assert load(path).pull_from == ({"host": "me@work", "dir": "C:/data", "machine": "work"},)
