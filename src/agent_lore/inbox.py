"""The drop box for a producer that can't reach the archive host directly (a machine off the private network).

A private git repo, used for nothing else, is transit only (docs/architecture.md):

- `send` (producer, `archive_host = "inbox"`): each archive not yet sent goes into the repo as parts under GitHub's file-size limit,
  with a manifest holding the whole file's sha256. Then commit and push.
- `receive` (archive host): rebuild each archive from its parts, check the sha256, move it into
  `archive/<machine>/`, then remove it from the repo. A mismatch stays in the repo and is reported.
  Once the repo is empty and its history has grown, history is replaced by a single commit
  (`--force-with-lease`, so a push that lands meanwhile is never lost).

The producer's clone is disposable: every run resets it to the remote, and what still needs sending comes
from the `pushed` table, as with `push`.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from agent_lore.collect import open_state
from agent_lore.config import Config
from agent_lore.push import _SCHEMA as _PUSHED, _SAFE, outgoing

PART_BYTES = 45 * 1024 * 1024  # GitHub rejects files over 100 MB and warns over 50 MB
WIPE_AFTER_COMMITS = 20
BRANCH = "main"
TRANSIT_README = "Transit only: agent-lore archives on their way to the archive host.\n"
_EMAIL = "agent-lore@localhost"
# Environment, not `-c`: a user's own GIT_AUTHOR_EMAIL would override `-c`, and the history check relies on it.
_IDENTITY = {"GIT_AUTHOR_NAME": "agent-lore", "GIT_AUTHOR_EMAIL": _EMAIL,
             "GIT_COMMITTER_NAME": "agent-lore", "GIT_COMMITTER_EMAIL": _EMAIL}

_RECEIVED = """
CREATE TABLE IF NOT EXISTS inbox_received (
    rel_path TEXT PRIMARY KEY,
    sha256 TEXT,
    size BIGINT,
    received_at TIMESTAMPTZ
)
"""


@dataclass
class InboxResult:
    sent: list[str] = field(default_factory=list)
    received: list[str] = field(default_factory=list)
    unchanged: int = 0
    wiped: bool = False
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"sent": self.sent, "received": self.received, "unchanged": self.unchanged,
                "wiped": self.wiped, "errors": self.errors[:20]}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Repo:
    def __init__(self, url: str, path: Path):
        self.url = url
        self.path = path

    def git(self, *args: str, check: bool = True) -> subprocess.CompletedProcess:
        return subprocess.run(["git", "-c", "core.symlinks=false", "-C", str(self.path), *args],
                              capture_output=True, text=True, check=check, env={**os.environ, **_IDENTITY})

    def sync(self) -> str | None:
        """Match the remote exactly; return its head, or None while the remote is empty."""
        if not (self.path / ".git").is_dir():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "clone", "-q", "-c", "core.symlinks=false", self.url, str(self.path)], capture_output=True, text=True, check=True)
        self.git("fetch", "-q", "--prune", "origin")
        head = self.git("rev-parse", "--verify", "-q", f"origin/{BRANCH}", check=False)
        if head.returncode != 0:
            self.git("checkout", "-q", "--orphan", BRANCH, check=False)
            return None
        self.git("checkout", "-q", "-B", BRANCH, f"origin/{BRANCH}")
        self.git("reset", "-q", "--hard", f"origin/{BRANCH}")
        self.git("clean", "-q", "-fdx")
        for folder, dirs, files in os.walk(self.path):  # a link left by an older clone would lead outside
            if ".git" in dirs:
                dirs.remove(".git")
            for name in dirs + files:
                if os.path.islink(os.path.join(folder, name)):
                    raise subprocess.CalledProcessError(1, ["git", "sync"], stderr=f"the drop box holds a link: {name}")
        return head.stdout.strip()

    def manifests(self) -> list[Path]:
        return sorted(self.path.rglob("*.manifest.json"))

    def commit_and_push(self, message: str) -> bool:
        self.git("add", "-A", ".")
        if not self.git("status", "--porcelain").stdout.strip():
            return False
        self.git("commit", "-q", "-m", message)
        self.git("push", "-q", "origin", f"HEAD:{BRANCH}")
        return True


def _write_parts(src: Path, dest: Path) -> list[str]:
    names = []
    with src.open("rb") as fh:
        for index, chunk in enumerate(iter(lambda: fh.read(PART_BYTES), b"")):
            name = f"{dest.name}.p{index:03d}"
            (dest.parent / name).write_bytes(chunk)
            names.append(name)
    return names


def send(cfg: Config, repo: Repo | None = None) -> InboxResult:
    result = InboxResult()
    if repo is None:
        if not cfg.inbox_repo:
            result.errors.append('archive_host = "inbox" needs inbox_repo in the config')
            return result
        repo = Repo(cfg.inbox_repo, cfg.data_dir / "state" / "inbox")
    con = open_state(cfg)
    try:
        con.execute(_PUSHED)
        pending = []
        for path, rel in outgoing(cfg):
            sha = _sha256(path)
            row = con.execute("SELECT sha256 FROM pushed WHERE rel_path = ?", [rel]).fetchone()
            if row is not None and row[0] == sha:
                result.unchanged += 1
            elif not _SAFE.fullmatch(rel):
                result.errors.append(f"{rel}: unsafe path")
            else:
                pending.append((path, rel, sha))
        if not pending:
            return result
        for attempt in range(2):  # the archive host may push (remove received files) at the same moment
            try:
                repo.sync()
                for path, rel, sha in pending:
                    dest = repo.path / cfg.machine / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    for old in dest.parent.glob(f"{dest.name}.p*"):
                        old.unlink()  # an older version of this week's archive that was never received
                    parts = _write_parts(path, dest)
                    manifest = {"machine": cfg.machine, "rel": rel, "sha256": sha, "size": path.stat().st_size,
                                "parts": parts}
                    Path(f"{dest}.manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
                repo.commit_and_push(f"{cfg.machine}: {', '.join(rel for _, rel, _ in pending)}")
                break
            except subprocess.CalledProcessError as exc:
                if attempt == 1:
                    result.errors.append(f"git {exc.cmd[-1] if exc.cmd else ''}: {(exc.stderr or '').strip()[:200]}")
                    return result
        now = datetime.now(timezone.utc)
        for path, rel, sha in pending:
            con.execute("INSERT OR REPLACE INTO pushed VALUES (?, ?, ?, ?)", [rel, sha, path.stat().st_size, now])
            result.sent.append(rel)
    finally:
        con.close()
    return result


def _plain(name: str) -> bool:
    """A relative path made only of ordinary names: nothing absolute, no ".", ".." or empty components."""
    return bool(_SAFE.fullmatch(name)) and all(piece not in ("", ".", "..") for piece in name.split("/"))


def receive(cfg: Config, repo: Repo | None = None) -> InboxResult:
    result = InboxResult()
    if not cfg.inbox_repo and repo is None:
        return result
    repo = repo or Repo(cfg.inbox_repo, cfg.data_dir / "state" / "inbox")
    con = open_state(cfg)
    try:
        con.execute(_RECEIVED)
        try:
            head = repo.sync()
        except subprocess.CalledProcessError as exc:
            result.errors.append(f"git: {(exc.stderr or '').strip()[:200]}")
            return result
        if head is None:
            return result
        for manifest_path in repo.manifests():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                machine, rel, sha = manifest["machine"], manifest["rel"], manifest["sha256"]
                if not (_SAFE.fullmatch(rel) and _SAFE.fullmatch(machine)) or machine == cfg.machine:
                    raise ValueError("unsafe or own path")
                if PurePosixPath(rel).parts[:2] != ("archive", machine) and PurePosixPath(rel).parts[0] != "snapshots":
                    raise ValueError("an archive must be under archive/<its machine>/")
                if not (_plain(rel) and _plain(machine) and "/" not in machine):
                    raise ValueError("unsafe path in manifest")
                if not all(_plain(name) and "/" not in name for name in manifest["parts"]):
                    raise ValueError("unsafe part name in manifest")
                parts = [manifest_path.parent / name for name in manifest["parts"]]
                if any(part.is_symlink() for part in parts):
                    raise ValueError("a part is a symlink")
                final = cfg.data_dir / rel
                final.parent.mkdir(parents=True, exist_ok=True)
                tmp = final.with_name(final.name + ".part")
                with tmp.open("wb") as out:
                    for part in parts:
                        out.write(part.read_bytes())
                if _sha256(tmp) != sha:
                    tmp.unlink()
                    result.errors.append(f"{machine}/{rel}: checksum mismatch, left in the inbox")
                    continue
                tmp.replace(final)
                con.execute("INSERT OR REPLACE INTO inbox_received VALUES (?, ?, ?, ?)",
                            [f"{machine}/{rel}", sha, final.stat().st_size, datetime.now(timezone.utc)])
                for part in parts:
                    part.unlink()
                manifest_path.unlink()
                result.received.append(f"{machine}/{rel}")
            except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                result.errors.append(f"{manifest_path.relative_to(repo.path).as_posix()}: {exc}")
        try:
            if result.received:
                repo.commit_and_push(f"received: {', '.join(result.received)}")
            result.wiped = _wipe_if_empty(repo)
        except subprocess.CalledProcessError as exc:
            result.errors.append(f"git: {(exc.stderr or '').strip()[:200]}")
    finally:
        con.close()
    return result


def _wipe_if_empty(repo: Repo) -> bool:
    """Replace a long, empty history with one commit, so the repo stays small. Never loses a concurrent push.

    Only for a repo that is agent-lore's alone: any other file, or any commit by someone else, and it is left be.
    """
    if repo.manifests() or set(repo.git("ls-files").stdout.splitlines()) - {"README.md"}:
        return False
    # Line by line, both names: an empty email, or a commit someone amended, must count as someone else's.
    if set(repo.git("log", "--format=%ae|%ce").stdout.splitlines()) - {f"{_EMAIL}|{_EMAIL}"}:
        return False
    readme = repo.path / "README.md"
    if readme.exists() and readme.read_text(encoding="utf-8", errors="replace") != TRANSIT_README:
        return False
    count = int(repo.git("rev-list", "--count", "HEAD").stdout.strip() or 0)
    if count < WIPE_AFTER_COMMITS:
        return False
    seen = repo.git("rev-parse", "HEAD").stdout.strip()
    repo.git("checkout", "-q", "--orphan", "fresh")
    repo.git("rm", "-rq", "--cached", "--ignore-unmatch", ".")
    readme.write_text(TRANSIT_README, encoding="utf-8")
    repo.git("add", "README.md")
    repo.git("commit", "-q", "-m", "inbox: history cleared (empty)")
    pushed = repo.git("push", "-q", f"--force-with-lease={BRANCH}:{seen}", "origin", f"HEAD:{BRANCH}", check=False)
    repo.git("checkout", "-q", "-B", BRANCH)
    repo.git("branch", "-q", "-D", "fresh", check=False)
    return pushed.returncode == 0
