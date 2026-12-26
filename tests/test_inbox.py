import hashlib
import json
import os
import subprocess

import pytest

from agent_lore import inbox
from agent_lore.config import Config
from agent_lore.inbox import Repo, receive, send

pytestmark = pytest.mark.skipif(subprocess.run(["git", "--version"], capture_output=True).returncode != 0,
                                reason="git not installed")


@pytest.fixture
def remote(tmp_path):
    path = tmp_path / "inbox.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(path)], check=True)
    return str(path)


def _producer(tmp_path, remote):
    cfg = Config(machine="work", data_dir=tmp_path / "work", dev_roots=[], archive_host="inbox", inbox_repo=remote)
    return cfg


def _host(tmp_path, remote):
    return Config(machine="archive-host", data_dir=tmp_path / "host", dev_roots=[], inbox_repo=remote)


def _archive(cfg, week, data: bytes):
    path = cfg.data_dir / "archive" / cfg.machine / f"{week}.tar.zst"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _files(remote, tmp_path=None):
    """Files on the remote's main branch (read from the bare repo, so nothing has to be deleted afterwards)."""
    out = subprocess.run(["git", "--git-dir", remote, "ls-tree", "-r", "--name-only", "main"],
                         capture_output=True, text=True)
    return sorted(line for line in out.stdout.splitlines() if line)


def test_archives_travel_in_parts_and_leave_the_inbox_once_received(tmp_path, remote, monkeypatch):
    monkeypatch.setattr(inbox, "PART_BYTES", 1000)
    producer, host = _producer(tmp_path, remote), _host(tmp_path, remote)
    big = bytes(range(256)) * 10  # 2,560 bytes: three parts
    _archive(producer, "2026-W42", big)
    sent = send(producer)
    assert (sent.sent, sent.errors) == (["archive/work/2026-W42.tar.zst"], [])
    assert _files(remote, tmp_path) == [
        "work/archive/work/2026-W42.tar.zst.manifest.json", "work/archive/work/2026-W42.tar.zst.p000",
        "work/archive/work/2026-W42.tar.zst.p001", "work/archive/work/2026-W42.tar.zst.p002"]
    assert send(producer).unchanged == 1  # nothing new: no commit

    got = receive(host)
    assert (got.received, got.errors) == (["work/archive/work/2026-W42.tar.zst"], [])
    assert (host.data_dir / "archive" / "work" / "2026-W42.tar.zst").read_bytes() == big
    assert _files(remote, tmp_path) == []


def test_a_rewritten_archive_replaces_the_unreceived_copy(tmp_path, remote):
    producer, host = _producer(tmp_path, remote), _host(tmp_path, remote)
    _archive(producer, "2026-W42", b"monday")
    send(producer)
    _archive(producer, "2026-W42", b"monday, rebuilt")
    assert send(producer).sent == ["archive/work/2026-W42.tar.zst"]
    receive(host)
    assert (host.data_dir / "archive" / "work" / "2026-W42.tar.zst").read_bytes() == b"monday, rebuilt"


def test_a_checksum_mismatch_stays_in_the_inbox(tmp_path, remote):
    producer, host = _producer(tmp_path, remote), _host(tmp_path, remote)
    _archive(producer, "2026-W42", b"good bytes")
    send(producer)
    repo = Repo(remote, tmp_path / "tamper")
    repo.sync()
    manifest = repo.path / "work/archive/work/2026-W42.tar.zst.manifest.json"
    data = json.loads(manifest.read_text())
    data["sha256"] = hashlib.sha256(b"other").hexdigest()
    manifest.write_text(json.dumps(data))
    repo.commit_and_push("tamper")
    got = receive(host)
    assert got.received == [] and "checksum mismatch" in got.errors[0]
    assert not (host.data_dir / "archive" / "work" / "2026-W42.tar.zst").exists()
    assert "work/archive/work/2026-W42.tar.zst.manifest.json" in _files(remote, tmp_path)


def test_a_manifest_cannot_write_outside_its_machines_folder(tmp_path, remote):
    host = _host(tmp_path, remote)
    repo = Repo(remote, tmp_path / "evil")
    repo.sync()
    (repo.path / "x").mkdir()
    (repo.path / "x" / "a.p000").write_bytes(b"x")
    (repo.path / "x" / "a.manifest.json").write_text(json.dumps(
        {"machine": "work", "rel": "archive/archive-host/2026-W42.tar.zst", "sha256": hashlib.sha256(b"x").hexdigest(),
         "parts": ["a.p000"]}))
    repo.commit_and_push("evil")
    got = receive(host)
    assert got.received == [] and got.errors
    assert not (host.data_dir / "archive" / "archive-host").exists()


def test_an_empty_inbox_with_a_long_history_is_squashed(tmp_path, remote, monkeypatch):
    monkeypatch.setattr(inbox, "WIPE_AFTER_COMMITS", 4)
    producer, host = _producer(tmp_path, remote), _host(tmp_path, remote)
    for week in ("2026-W42", "2026-W43"):
        _archive(producer, week, week.encode())
        send(producer)
        result = receive(host)
    assert result.wiped
    log = subprocess.run(["git", "--git-dir", remote, "rev-list", "--count", "main"], capture_output=True, text=True)
    assert log.stdout.strip() == "1"
    _archive(producer, "2026-W44", b"after the wipe")  # the producer's clone copes with rewritten history
    assert send(producer).sent == ["archive/work/2026-W44.tar.zst"]
    assert receive(host).received == ["work/archive/work/2026-W44.tar.zst"]


def test_send_without_a_repo_is_an_error_and_receive_without_one_does_nothing(tmp_path):
    cfg = Config(machine="work", data_dir=tmp_path, dev_roots=[], archive_host="inbox")
    assert send(cfg).errors
    assert receive(Config(machine="archive-host", data_dir=tmp_path, dev_roots=[])).as_dict()["received"] == []


@pytest.mark.skipif(not hasattr(os, "symlink") or os.name == "nt", reason="needs links")
def test_a_link_in_the_drop_box_is_never_followed(tmp_path, remote):
    """A committed link arrives as a plain file, so writing under its name cannot leave the checkout."""
    other = tmp_path / "other"
    subprocess.run(["git", "clone", "-q", str(remote), str(other)], check=True)
    os.symlink(tmp_path, other / "out")
    for args in (["add", "out"], ["-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "link"],
                 ["push", "-q", "origin", "HEAD:main"]):
        subprocess.run(["git", "-C", str(other), *args], check=True)
    repo = Repo(str(remote), tmp_path / "checkout")
    repo.sync()
    assert not (repo.path / "out").is_symlink()


@pytest.mark.skipif(os.name == "nt", reason="needs links")
def test_a_checkout_made_before_links_were_disabled_is_not_followed(tmp_path, remote):
    other = tmp_path / "other"
    subprocess.run(["git", "clone", "-q", str(remote), str(other)], check=True)
    os.symlink(tmp_path, other / "out")
    for args in (["add", "out"], ["-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "link"],
                 ["push", "-q", "origin", "HEAD:main"]):
        subprocess.run(["git", "-C", str(other), *args], check=True)
    old = tmp_path / "checkout"
    subprocess.run(["git", "clone", "-q", "-b", "main", str(remote), str(old)], check=True)  # an ordinary clone
    assert (old / "out").is_symlink()
    repo = Repo(str(remote), old)
    try:
        repo.sync()
    except subprocess.CalledProcessError:
        return  # refused
    assert not (old / "out").is_symlink()


def _commit_as_someone_else(tmp_path, remote, name):
    mine = tmp_path / "mine"
    subprocess.run(["git", "clone", "-q", remote, str(mine)], check=True)
    (mine / name).write_text("my own notes\n")
    for args in (["add", name], ["commit", "-qm", "mine"], ["push", "-q", "origin", "HEAD:main"]):
        subprocess.run(["git", "-C", str(mine), *args], check=True)


@pytest.mark.parametrize("name", ["notes.md", "README.md"])
def test_a_repo_with_someone_elses_work_is_never_rewritten(tmp_path, remote, monkeypatch, name):
    monkeypatch.setattr(inbox, "WIPE_AFTER_COMMITS", 2)
    _commit_as_someone_else(tmp_path, remote, name)
    producer, host = _producer(tmp_path, remote), _host(tmp_path, remote)
    for week in ("2026-W42", "2026-W43"):
        _archive(producer, week, week.encode())
        send(producer)
        assert not receive(host).wiped
    log = subprocess.run(["git", "--git-dir", remote, "log", "--format=%s", "main"], capture_output=True, text=True)
    assert "mine" in log.stdout.split()


def _squash_after(tmp_path, remote, monkeypatch, *commit_env):
    monkeypatch.setattr(inbox, "WIPE_AFTER_COMMITS", 2)
    mine = tmp_path / "mine"
    subprocess.run(["git", "clone", "-q", remote, str(mine)], check=True)
    env = {**os.environ, **dict(commit_env)}
    for i in range(3):
        (mine / "README.md").write_text(f"my project {i}\n")
        for args in (["add", "README.md"], ["commit", "-qm", f"mine {i}"]):
            subprocess.run(["git", "-C", str(mine), *args], check=True, env=env)
    subprocess.run(["git", "-C", str(mine), "push", "-q", "origin", "HEAD:main"], check=True)
    return receive(_host(tmp_path, remote)).wiped


@pytest.mark.parametrize("env", [
    [("GIT_AUTHOR_EMAIL", ""), ("GIT_COMMITTER_EMAIL", "")],          # no email at all
    [("GIT_AUTHOR_EMAIL", "agent-lore@localhost")],                   # someone amended an agent-lore commit
    [("GIT_AUTHOR_EMAIL", "agent-lore@localhost"), ("GIT_COMMITTER_EMAIL", "agent-lore@localhost")],  # our names, their file
])
def test_a_history_that_is_not_clearly_ours_is_kept(tmp_path, remote, monkeypatch, env):
    assert not _squash_after(tmp_path, remote, monkeypatch, *env)
