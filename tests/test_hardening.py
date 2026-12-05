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
    "ASIAABCDEFGHIJKLMNOP",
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
