from dataclasses import replace
import hashlib
import json
import os
import subprocess
from pathlib import Path

from agent_lore import context
from agent_lore.config import Config
from agent_lore.context import build_manifest, write_manifest

SECRET = "sk-PLANTED-SECRET-0123456789"


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                   env={**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
                        "GIT_COMMITTER_EMAIL": "t@t"})


def _repo(path: Path) -> str:
    path.mkdir(parents=True)
    _git(path, "init", "-q", "-b", "main")
    (path / "AGENTS.md").write_text("rules v1\n")
    _git(path, "add", "AGENTS.md")
    _git(path, "commit", "-q", "-m", "init")
    return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def _cfg(tmp, roots):
    return Config(machine="laptop", data_dir=tmp / "data", dev_roots=[str(r) for r in roots])


def _no_run(argv, timeout=5.0):
    """Real git (tests build real repos), no agent CLIs."""
    return context._run(argv, timeout) if argv[0].startswith("git") else None


def _by_path(entries):
    return {e["path"]: e for e in entries}


def test_manifest_records_repos_files_and_hashes_never_contents(tmp_path):
    home = tmp_path / "home"
    dev = tmp_path / "dev"
    head = _repo(dev / "alpha")
    (dev / "alpha" / "AGENTS.md").write_text("rules v2\n")  # dirty
    (dev / "alpha" / ".claude").mkdir()
    (dev / "alpha" / ".claude/settings.local.json").write_text(json.dumps({"token": SECRET}))
    (dev / "notarepo").mkdir()
    (home / ".claude/rules").mkdir(parents=True)
    (home / ".claude/rules/a.md").write_bytes(b"be nice\n")  # text mode would write CRLF on Windows
    (home / ".claude/settings.json").write_text(json.dumps({"env": {"KEY": SECRET}}))
    m = build_manifest(_cfg(tmp_path, [dev]), home=home, run=_no_run)
    repos = {r["path"]: r for r in m["repos"]}
    assert set(repos) == {(dev / "alpha").as_posix()}
    r = repos[(dev / "alpha").as_posix()]
    assert (r["head"], r["branch"], r["dirty"]) == (head, "main", True)
    files = _by_path(m["files"])
    rule = files["~/.claude/rules/a.md"]
    assert rule["sha256"] == hashlib.sha256(b"be nice\n").hexdigest() and rule["size"] == 8 and rule["present"]
    assert files["~/.claude/settings.json"]["sha256"] == hashlib.sha256((home / ".claude/settings.json").read_bytes()).hexdigest()
    proj = _by_path(m["files"])
    assert proj[(dev / "alpha/.claude/settings.local.json").as_posix()]["present"]
    assert SECRET not in json.dumps(m)  # hashes and paths only
    assert "rules v2" not in json.dumps(m) and "be nice" not in json.dumps(m)


def test_missing_things_are_recorded_absent_not_errors(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    m = build_manifest(_cfg(tmp_path, [tmp_path / "nowhere"]), home=home, run=_no_run)
    files = _by_path(m["files"])
    assert files["~/.codex/config.toml"]["present"] is False
    assert files["~/.claude/rules"]["present"] is False
    assert m["repos"] == []
    assert m["machine"] == "laptop" and m["schema"] == 1 and m["os"]["system"]


def test_symlinked_rules_resolve_into_their_repo(tmp_path, symlinks):
    home = tmp_path / "home"
    rules_repo = tmp_path / "ProjectA"
    head = _repo(rules_repo)
    (rules_repo / "rules").mkdir()
    (rules_repo / "rules/x.md").write_text("x\n")
    (home / ".claude").mkdir(parents=True)
    (home / ".claude/rules").symlink_to(rules_repo / "rules")
    m = build_manifest(_cfg(tmp_path, []), home=home, run=_no_run)
    files = _by_path(m["files"])
    assert files["~/.claude/rules/x.md"]["present"]
    assert files["~/.claude/rules"]["real"] == (rules_repo / "rules").resolve().as_posix()
    repos = {r["path"]: r for r in m["repos"]}
    assert repos[rules_repo.resolve().as_posix()]["head"] == head  # found through the symlink, not a dev root


def test_repo_roles_come_from_config(tmp_path):
    home = tmp_path / "home"
    dev = tmp_path / "dev"
    _repo(dev / "RulesRepo")
    _repo(dev / "HooksRepo")
    _repo(dev / "other")
    cfg = replace(_cfg(tmp_path, [dev]), repo_roles=(("rulesrepo", "rules"), ("hooksrepo", "hooks")))
    m = build_manifest(cfg, home=home, run=_no_run)
    roles = {Path(r["path"]).name: r.get("role") for r in m["repos"]}
    assert roles == {"RulesRepo": "rules", "HooksRepo": "hooks", "other": None}


def test_no_repo_roles_by_default(tmp_path):
    dev = tmp_path / "dev"
    _repo(dev / "RulesRepo")
    m = build_manifest(_cfg(tmp_path, [dev]), home=tmp_path / "home", run=_no_run)
    assert [r.get("role") for r in m["repos"]] == [None]


def test_agent_versions_are_best_effort(tmp_path):
    home = tmp_path / "home"
    home.mkdir()

    def fake(argv, timeout=5.0):
        if argv[0] == "claude":
            return "2.5.1 (Claude Code)\n"
        if argv[0] == "codex":
            raise subprocess.TimeoutExpired(argv, timeout)
        return context._run(argv, timeout) if argv[0].startswith("git") else None

    m = build_manifest(_cfg(tmp_path, []), home=home, run=fake)
    assert m["agents"]["claude"] == "2.5.1 (Claude Code)"
    assert m["agents"]["codex"] is None and m["agents"]["gemini"] is None


def test_write_manifest_is_stable_until_something_changes(tmp_path):
    home = tmp_path / "home"
    (home / ".claude").mkdir(parents=True)
    rule = home / ".claude/settings.json"
    rule.write_text("{}")
    cfg = _cfg(tmp_path, [])
    p1, wrote1 = write_manifest(cfg, "2026-W45", home=home, run=_no_run)
    p2, wrote2 = write_manifest(cfg, "2026-W45", home=home, run=_no_run)
    assert p1 == p2 == tmp_path / "data/raw/laptop/_context/2026-W45.json"
    assert (wrote1, wrote2) == (True, False)  # same content: not rewritten (no timestamp churn)
    rule.write_text('{"changed": 1}')
    assert write_manifest(cfg, "2026-W45", home=home, run=_no_run)[1] is True
    data = json.loads(p1.read_text())
    assert data["iso_week"] == "2026-W45" and "collected_at" in data
