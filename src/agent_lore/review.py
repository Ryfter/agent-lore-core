"""`agent-lore review` (docs/architecture.md): accept, reject (with a reason) or defer a proposal.

Accept writes the change to a new branch `agent-lore/<id>` in the target repo on this machine, through a
temporary git worktree, so the repo's own checkout and any uncommitted work in it are never touched. It never
commits to the current branch and never pushes unless asked. A producer (archive_host set) reviews proposals
drafted on the archive host: `--fetch` copies them here first, and each decision is copied back so the host
won't re-propose a rejected pattern.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from agent_lore.config import Config
from agent_lore.proposals import diff, find_repo, load_all, new_content, proposals_dir, save

_SSH = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=20"]


def _remote(cfg: Config) -> str | None:
    if not cfg.archive_host or cfg.archive_host == "inbox" or not cfg.archive_host_dir:
        return None
    return f"{cfg.archive_host}:{cfg.archive_host_dir.rstrip('/')}/proposals"


def fetch(cfg: Config, run=subprocess.run) -> dict:
    """Copy the host's proposals here; a decision already made here is kept."""
    remote = _remote(cfg)
    if remote is None:
        return {"fetched": 0, "skipped": "no archive host"}
    local = {p["id"]: p for p in load_all(cfg)}
    with tempfile.TemporaryDirectory() as tmp:
        run(["scp", "-q", *_SSH, f"{remote}/*.json", tmp], check=True)
        fetched = 0
        for path in Path(tmp).glob("*.json"):
            proposal = json.loads(path.read_text(encoding="utf-8"))
            mine = local.get(proposal["id"])
            if mine is None or (mine["status"] == "pending" and proposal["status"] != "pending"):
                save(cfg, proposal)
                fetched += 1
    return {"fetched": fetched}


def _send(cfg: Config, proposal: dict, run=subprocess.run) -> None:
    remote = _remote(cfg)
    if remote is not None:
        run(["scp", "-q", *_SSH, str(proposals_dir(cfg) / f"{proposal['id']}.json"), remote + "/"], check=True)


def get(cfg: Config, pid: str) -> dict:
    matches = [p for p in load_all(cfg) if p["id"].startswith(pid)]
    if len(matches) != 1:
        raise SystemExit(f"{'no' if not matches else 'more than one'} proposal matches {pid!r}")
    return matches[0]


def _inside(root: Path, rel: str) -> Path:
    """`root / rel`, refusing absolute paths, "..", ".git" and links that lead outside `root`."""
    parts = Path(rel).parts
    path = root / rel
    if (not parts or Path(rel).is_absolute() or ".." in parts or ".git" in (p.lower() for p in parts)
            or not path.resolve().is_relative_to(root.resolve())):
        raise SystemExit(f"refusing proposal target outside the repo: {rel!r}")
    return path


def _current(cfg: Config, proposal: dict) -> tuple[Path, str | None]:
    repo = find_repo(cfg, proposal["target"]["repo"])
    if repo is None:
        raise SystemExit(f"repo {proposal['target']['repo']} is not under a dev root on this machine")
    path = _inside(repo, proposal["target"]["path"])
    return repo, path.read_text(encoding="utf-8") if path.is_file() else None


def label(p: dict) -> str:
    """Where a proposal's change goes, for lists."""
    t = p["target"]
    return f"{t['repo']}/{t['path']}" if t["path"] else ("design" if p.get("kind") == "design" else t["scope"])


def _printable(text: str) -> str:
    """Model-written text can carry terminal escapes that hide lines; show them instead of obeying them."""
    return "".join(c if c in "\n\t" or c.isprintable() else f"\\u{ord(c):04x}" for c in text)


def _line(value) -> str:
    return _printable(str(value)).replace("\n", " ").replace("\t", " ")


def show(cfg: Config, pid: str) -> str:
    return _printable(_show(cfg, pid))


def _show(cfg: Config, pid: str) -> str:
    p = get(cfg, pid)
    ev = p["evidence"]
    if p.get("kind") == "manual":
        return "\n".join([f"{p['id']}  [{p['status']}]  pattern {p['pattern_id']}  (recorded by hand)",
                          f"fix     : {p['title']}", f"live    : {p.get('live_at', '')[:10]}",
                          f"loaded by: {', '.join(p['target']['agents'])} ({p['target']['scope']})",
                          f"success : pattern drops {p['success_check']['target_reduction']}%",
                          f"note    : {p['rationale']}" if p.get("rationale") else ""]).rstrip()
    lines = [f"{p['id']}  [{p['status']}]  pattern {p['pattern_id']}",
             f"problem : {ev['category']} / {ev['tool_class']}: {ev['signature']}",
             f"seen    : {ev['incidents']} times in {ev['sessions']} sessions; weekly {ev['weekly']}; {ev['agents']}",
             f"projects: {ev['project_list']}",
             *[f"example : {e['sid']} turns {e['turn_from']}-{e['turn_to']}" for e in ev.get("examples", [])],
             f"target  : {label(p)} ({p['target']['scope']}, loaded by {', '.join(p['target']['agents'])})",
             f"success : pattern drops {p['success_check']['target_reduction']}% from weekly {ev['weekly']}",
             f"why     : {p['rationale']}", ""]
    if p.get("kind") == "design":
        lines += ["design (never applied automatically; you or an agent build it):", "", f"## {p['title']}", "", p["text"]]
    else:
        try:
            _, current = _current(cfg, p)
            lines.append(diff(p, current))
        except SystemExit as exc:
            lines += [f"(no diff: {exc})", "", f"## {p['title']}", "", p["text"]]
    if p.get("supersedes"):
        lines.append(f"(drafted again: the fix {p['supersedes']} went live and did not cut the pattern)")
    if p.get("reason"):
        lines.append(f"reason: {p['reason']}")
    return "\n".join(lines)


def listing(cfg: Config, status: str | None = "pending") -> list[list]:
    return [[_line(p["id"]), _line(p["status"]), _line(p["evidence"].get("incidents", "-")), _line(p["evidence"].get("sessions", "-")),
             _line(label(p)), _line(p["title"])]
            for p in load_all(cfg) if status in (None, p["status"])]


def record(cfg: Config, pattern_id: str, title: str, live: datetime, agents: list[str], scope: str = "global",
           reduction: int = 50, note: str = "", repo: str = "", now: datetime | None = None) -> dict:
    """A fix made by hand (a tool, a hook), recorded as an accepted, live proposal so outcomes can measure it."""
    now = now or datetime.now(timezone.utc)
    p = {"id": hashlib.sha256(f"{pattern_id}|{title}|{now.isoformat()}".encode()).hexdigest()[:10],
         "pattern_id": pattern_id, "created_at": now.isoformat(), "status": "accepted", "reason": "", "kind": "manual",
         "target": {"repo": repo, "path": "", "scope": scope, "agents": agents}, "title": title, "text": note or title,
         "rationale": note, "evidence": {}, "decided_at": now.isoformat(),
         "success_check": {"pattern_id": pattern_id, "rules": "", "weekly_before": "", "target_reduction": reduction},
         "live_at": live.astimezone(timezone.utc).isoformat()}
    save(cfg, p)
    _send(cfg, p)
    return p


def _git(repo: Path, *args: str, run=subprocess.run) -> str:
    out = run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit(f"git {' '.join(args)}: {(out.stderr or out.stdout).strip()[-300:]}")
    return out.stdout.strip()


def _base(repo: Path) -> str:
    for ref in ("main", "master"):
        if subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", "-q", ref],
                          capture_output=True).returncode == 0:
            return ref
    return "HEAD"


def accept(cfg: Config, pid: str, push: bool = False, now: datetime | None = None) -> dict:
    p = get(cfg, pid)
    if p["status"] == "accepted":
        raise SystemExit(f"{p['id']} is already accepted (branch {p.get('branch')})")
    if p.get("kind") == "design":  # nothing to write: the owner builds it, then `review live` starts the measurement
        p.update(status="accepted", decided_at=(now or datetime.now(timezone.utc)).isoformat())
        save(cfg, p)
        _send(cfg, p)
        return {"id": p["id"], "kind": "design",
                "next": f"build it, then: agent-lore review live {p['id']} --date YYYY-MM-DD"}
    repo, _ = _current(cfg, p)
    branch = f"agent-lore/{p['id']}"
    base = _base(repo)
    with tempfile.TemporaryDirectory() as tmp:
        tree = Path(tmp) / "wt"
        if subprocess.run(["git", "-C", str(repo), "rev-parse", "-q", "--verify", f"refs/heads/{branch}"],
                          capture_output=True).returncode == 0:
            raise SystemExit(f"branch {branch} already exists in {repo}: delete or rename it, then accept again")
        try:
            _git(repo, "worktree", "add", "-q", "--detach", str(tree), base)
            target = _inside(tree, p["target"]["path"])
            current = target.read_text(encoding="utf-8") if target.is_file() else None
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(new_content(p, current), encoding="utf-8")
            ev = p["evidence"]
            message = (f"agent-lore: {p['title']}\n\n{p['rationale']}\n\n"
                       f"Pattern {p['pattern_id']}: {ev['signature']} — {ev['incidents']} times in "
                       f"{ev['sessions']} sessions ({ev['agents']}). Proposal {p['id']}.")
            _git(tree, "add", "--", p["target"]["path"])
            _git(tree, "commit", "-q", "-m", message)
            commit = _git(tree, "rev-parse", "--short", "HEAD")
            _git(tree, "branch", branch, "HEAD")  # fails, changing nothing, if someone made it meanwhile
        finally:
            if tree.exists():  # only the worktree made here; a repo-wide prune could drop someone else's
                _git(repo, "worktree", "remove", "--force", str(tree))
    push_error = ""
    if push:
        try:
            _git(repo, "push", "-q", "-u", "origin", branch)
        except (subprocess.CalledProcessError, SystemExit, RuntimeError) as exc:
            push_error = f"{getattr(exc, 'stderr', None) or exc}".strip()[:200]
    p.update(status="accepted", branch=branch, commit=commit, base=base, pushed=push and not push_error,
             decided_at=(now or datetime.now(timezone.utc)).isoformat())
    save(cfg, p)
    _send(cfg, p)
    done = {"id": p["id"], "repo": str(repo), "branch": branch, "commit": commit, "base": base, "pushed": p["pushed"]}
    if push_error:
        done["next"] = f"the branch is committed but the push failed ({push_error}); push it with git"
    return done


def decide(cfg: Config, pid: str, status: str, reason: str = "", now: datetime | None = None) -> dict:
    if status == "rejected" and not reason.strip():
        raise SystemExit("a rejection needs --reason (it is kept, and the pattern is not proposed again)")
    p = get(cfg, pid)
    p.update(status=status, reason=reason.strip(), decided_at=(now or datetime.now(timezone.utc)).isoformat())
    save(cfg, p)
    _send(cfg, p)
    return {"id": p["id"], "status": status}
