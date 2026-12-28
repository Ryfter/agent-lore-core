"""Context manifest: which rules, settings and hooks were active when a week's chats were collected.

Records paths, sha256 hashes, sizes, mtimes and repo HEADs, never file contents (settings can hold secrets).
Written to raw/<machine>/_context/<iso_week>.json, so it rides archive, push and unpack like any collected file,
and loaded into `context_snapshots` at ingest. Anything missing is recorded as absent, never an error.
"""
from __future__ import annotations
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from agent_lore import discovery
from agent_lore.config import Config

SCHEMA = 1
AGENT = "_context"
_HASH_LIMIT = 20 * 1024 * 1024  # bigger files keep size and mtime but no hash
_MAX_FILES_PER_DIR = 3000
_SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv"}
_GIT = "git.exe" if sys.platform == "win32" else "git"

# Home-relative global locations; a trailing "/" marks a folder that is walked.
_GLOBALS = (
    ".claude/rules/", ".claude/settings.json", ".claude/settings.local.json", ".claude/skills/", ".claude/hooks/",
    ".codex/AGENTS.md", ".codex/config.toml", ".kiro/steering/", ".cursor/rules/", ".config/opencode/opencode.jsonc",
)
_REPO_FILES = ("CLAUDE.md", "AGENTS.md", "GEMINI.md", "GROK.md", ".claude/settings.json", ".claude/settings.local.json")
_AGENT_CLIS = {
    "claude": ["claude", "--version"], "codex": ["codex", "--version"], "gemini": ["gemini", "--version"],
    "opencode": ["opencode", "--version"], "grok": ["grok", "--version"], "kiro": ["kiro-cli", "--version"],
    "cursor": ["cursor", "--version"],
}

Runner = Callable[..., "str | None"]

def _run(argv: list[str], timeout: float = 5.0) -> str | None:
    """stdout of a short command, or None when it is missing, fails or is slow."""
    try:
        out = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout if out.returncode == 0 else None

def _call(run: Runner, argv: list[str]) -> str | None:
    try:
        return run(argv, timeout=5.0)
    except (OSError, subprocess.SubprocessError):
        return None

def _git(run: Runner, repo: Path, *args: str) -> str | None:
    out = _call(run, [_GIT, "-C", repo.as_posix(), *args])
    return None if out is None else out.strip()

def _file_entry(path: Path, shown: str) -> dict:
    try:
        st = path.stat()
    except OSError:
        return {"path": shown, "present": False}
    entry: dict = {"path": shown, "present": True, "size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": None}
    if st.st_size <= _HASH_LIMIT:
        digest = hashlib.sha256()
        try:
            with path.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                    digest.update(chunk)
            entry["sha256"] = digest.hexdigest()
        except OSError:
            entry["present"] = False
            entry.pop("sha256")
    return entry

def _walk(root: Path, shown: str) -> list[dict]:
    out: list[dict] = []
    for dirpath, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
        for name in sorted(names):
            if len(out) >= _MAX_FILES_PER_DIR:
                return out
            full = Path(dirpath) / name
            out.append(_file_entry(full, shown + "/" + full.relative_to(root).as_posix()))
    return out

def _global_files(home: Path) -> tuple[list[dict], list[Path]]:
    """Entries for the global rule/settings locations, plus the real folders of symlinked ones."""
    files: list[dict] = []
    real_dirs: list[Path] = []
    for rel in _GLOBALS:
        shown = "~/" + rel.rstrip("/")
        path = home / rel.rstrip("/")
        if not rel.endswith("/"):
            files.append(_file_entry(path, shown))
            continue
        try:
            is_folder = path.is_dir()
        except OSError:  # Windows refuses to follow some folder links in an ssh login
            is_folder = False
        if not is_folder:
            files.append({"path": shown, "present": False})
            continue
        real = path.resolve()
        top: dict = {"path": shown, "present": True}
        if real != path:
            top["real"] = real.as_posix()
            real_dirs.append(real)
        files.append(top)
        files.extend(_walk(path, shown))
    return files, real_dirs

def _repo_info(run: Runner, repo: Path, role: str | None) -> dict:
    head = _git(run, repo, "rev-parse", "HEAD")
    branch = _git(run, repo, "rev-parse", "--abbrev-ref", "HEAD")
    status = _git(run, repo, "status", "--porcelain")
    return {"path": repo.as_posix(), "role": role, "head": head or None, "branch": branch or None,
            "dirty": None if status is None else bool(status)}

def _role(cfg: Config, path: Path) -> str | None:
    return dict(cfg.repo_roles).get(path.name.lower())

def _dev_repos(cfg: Config) -> list[Path]:
    found: list[Path] = []
    for root in cfg.dev_roots:
        base = Path(root).expanduser()
        try:
            children = sorted(base.iterdir())
        except OSError:
            continue
        found.extend(child for child in children if (child / ".git").exists())
    return found

def build_manifest(cfg: Config, home: Path | None = None, run: Runner | None = None,
                   unseen: list[dict] | None = None) -> dict:
    """The manifest as a dict. `run` runs a command (argv, timeout=) and is a seam for tests."""
    home = Path.home() if home is None else home
    run = _run if run is None else run
    files, real_dirs = _global_files(home)

    repo_paths: dict[str, tuple[Path, str | None]] = {}
    for repo in _dev_repos(cfg):
        repo_paths[repo.resolve().as_posix()] = (repo, _role(cfg, repo))
    for real in real_dirs:  # ~/.claude/rules is a symlink into ProjectA: record the repo it really lives in
        top = _git(run, real, "rev-parse", "--show-toplevel")
        if top:
            top_path = Path(top)
            repo_paths.setdefault(top_path.resolve().as_posix(), (top_path, _role(cfg, top_path)))

    repos: list[dict] = []
    for _, (repo, role) in sorted(repo_paths.items()):
        repos.append(_repo_info(run, repo, role))
        for rel in _REPO_FILES:
            files.append(_file_entry(repo / rel, (repo / rel).as_posix()))

    agents: dict[str, str | None] = {}
    for name, argv in _AGENT_CLIS.items():
        out = _call(run, argv)
        agents[name] = (out.strip().splitlines() or [None])[0] if out and out.strip() else None
    return {
        "schema": SCHEMA,
        "machine": cfg.machine,
        "iso_week": None,
        "collected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "os": {"system": platform.system(), "release": platform.release(), "machine": platform.machine()},
        "agents": agents,
        "repos": repos,
        "files": files,
        # Chat histories nothing collects. The scan is slow, so a week's manifest keeps its first answer.
        "uncollected": discovery.scan(home) if unseen is None else unseen,
    }

def _same(a: dict, b: dict) -> bool:
    """Equal apart from the timestamp, so an unchanged context is not rewritten (and re-archived) each run."""
    return {k: v for k, v in a.items() if k != "collected_at"} == {k: v for k, v in b.items() if k != "collected_at"}

def manifest_path(cfg: Config, iso_week: str) -> Path:
    return cfg.data_dir / "raw" / cfg.machine / AGENT / f"{iso_week}.json"

def write_manifest(cfg: Config, iso_week: str, home: Path | None = None, run: Runner | None = None) -> tuple[Path, bool]:
    """Write this week's manifest; returns (path, wrote). wrote is False when the file already says the same."""
    path = manifest_path(cfg, iso_week)
    try:
        before = json.loads(path.read_text())
    except (OSError, ValueError):
        before = None
    unseen = before.get("uncollected") if isinstance(before, dict) else None
    manifest = build_manifest(cfg, home=home, run=run, unseen=unseen)
    manifest["iso_week"] = iso_week
    try:
        if before is not None and _same(before, manifest):
            return path, False
    except (OSError, ValueError, AttributeError):
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=1, sort_keys=True))
    os.replace(tmp, path)
    return path, True
