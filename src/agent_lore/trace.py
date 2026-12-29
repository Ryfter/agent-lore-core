"""Trace each "fix" commit to the commit that introduced the bug, and that commit to the session that made it.

All code, no model. Links, strongest first:
  commit  a session ran `git commit` within minutes of the commit and shows its hash or subject
  edit    a session edited one of the blamed files in the days before the commit
  window  a session of this project was running when the commit was made (weak: do not count it)
  none
Results hold session ids, so they belong in the data folder, never in a repository.
"""
from __future__ import annotations

import json
import re
import subprocess
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import duckdb

from agent_lore.config import Config
from agent_lore.db import db_path

FIX = re.compile(r"^fix\b", re.IGNORECASE)
HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+")
COMMIT_SLACK = timedelta(minutes=10)
EDIT_WINDOW = timedelta(hours=72)
# A test runner at the start of one command of the line, so `git add tests/test_x.py` is not a test run.
TEST_COMMAND = re.compile(
    r"^\s*(?:\w+=\S+\s+)*(?:(?:uv|poetry)\s+run\s+(?:--\S+\s+)*)?(?:(?:python3?|py|pwsh|bash|sh)\s+(?:-\S+\s+)*)?"
    r"(?:pytest|unittest|invoke-pester|npm\s+(?:run\s+)?test|cargo\s+test|go\s+test|vitest|jest"
    r"|(?:\S*[/\\])?test[-_][\w-]+\.(?:ps1|py|sh))\b", re.IGNORECASE)
_SEGMENT = re.compile(r"&&|\|\||[;|\n]")
_PATCH_FILE = re.compile(r"\*\*\* (?:Update|Add|Delete) File: ([^\n]+)")
_NOT_CODE = re.compile(r"(^|/)(docs|tests?)/|(^|/)test_|\.(md|txt|lock|svg|png)$", re.IGNORECASE)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=True,
                          text=True, encoding="utf-8", errors="replace").stdout


def _when(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _fix_commits(repo: Path) -> list[tuple[str, str]]:
    out = _git(repo, "log", "--no-merges", "--format=%H%x09%s")
    rows = [line.split("\t", 1) for line in out.splitlines()]
    return [(sha, subject) for sha, subject in rows if FIX.match(subject)]


def _blame(repo: Path, fix: str) -> tuple[Counter, dict[str, set[str]]]:
    """Lines per earlier commit among those the fix changed (or, for pure additions, the line they follow)."""
    lines: Counter = Counter()
    files: dict[str, set[str]] = {}
    names = _git(repo, "diff", "--name-only", "--diff-filter=MD", "--no-renames", f"{fix}^", fix).splitlines()
    for path in (name for name in names if not _NOT_CODE.search(name)):
        diff = _git(repo, "diff", "-U0", "--no-renames", f"{fix}^", fix, "--", path)
        for match in filter(None, map(HUNK.match, diff.splitlines())):
            start, count = int(match[1]), int(match[2] if match[2] is not None else 1)
            start, count = max(start, 1), max(count, 1)
            out = _git(repo, "blame", "--porcelain", "-w", "-L", f"{start},+{count}", f"{fix}^", "--", path)
            for sha in re.findall(r"^([0-9a-f]{40}) \d+ \d+", out, re.MULTILINE):
                lines[sha] += 1
                files.setdefault(sha, set()).add(path)
    return lines, files


def _calls(cfg: Config, name: str) -> list[dict]:
    """Every shell and edit call. `mine` marks sessions filed under this project (worktrees are <project>-<suffix>);
    a session started in a parent folder is filed elsewhere and still has to be found."""
    con = duckdb.connect(str(db_path(cfg)), read_only=True)
    try:
        rows = con.execute(
            """
            SELECT c.sid, s.agent, c.tool_class, c.key_arg, c.input_json, left(c.result_text, 4000), t.ts, c.is_error, c.seq, c.turn_seq,
                   coalesce(lower(s.project) = ? OR starts_with(lower(s.project), ?), FALSE)
            FROM tool_calls c
            JOIN sessions s ON s.sid = c.sid
            JOIN turns t ON t.sid = c.sid AND t.seq = c.turn_seq
            WHERE c.tool_class IN ('shell', 'edit')
            """, [name.lower(), name.lower() + "-"]).fetchall()
    finally:
        con.close()
    keys = ("sid", "agent", "tool_class", "key_arg", "input_json", "result_text", "ts", "is_error", "seq", "turn_seq", "mine")
    calls = [dict(zip(keys, row, strict=True), name=name) for row in rows]
    for call in calls:
        call["at"] = _when(call.pop("ts"))
    return sorted((c for c in calls if c["at"]), key=lambda c: (c["at"], c["sid"], c["turn_seq"] or 0, c["seq"] or 0))


def _made_commit(call: dict, sha: str, subject: str, at: datetime) -> bool:
    command = call["key_arg"] or ""
    if call["tool_class"] != "shell" or call["is_error"] or "commit" not in command:
        return False
    if abs(call["at"] - at) > COMMIT_SLACK:
        return False
    # The hash is proof from anywhere. The subject alone ("fix: typo") could be another repository's.
    return sha[:7] in (call["result_text"] or "") or (call["mine"] and subject in command)


def _edited_files(call: dict) -> list[str]:
    """The files an edit call wrote, never other text it merely mentions."""
    found = [call["key_arg"]] if call["key_arg"] else []
    if not found:
        try:
            data = json.loads(call["input_json"] or "")
        except ValueError:
            data = call["input_json"]
        if isinstance(data, dict):
            found = [str(data[k]) for k in ("file_path", "path", "target_file", "filePath") if data.get(k)]
            data = " ".join(str(v) for v in data.values())
        found = found or _PATCH_FILE.findall(str(data).replace("\\n", "\n"))
    return [re.sub(r"\\+", "/", path.strip()) for path in found]


def _edits(call: dict, paths: set[str]) -> bool:
    if call["tool_class"] != "edit" or call["is_error"]:
        return False
    name = re.escape(call["name"])
    for file in _edited_files(call):
        for path in paths:
            if call["mine"] and (file == path or file.endswith("/" + path)):
                return True
            # Elsewhere the path itself must name this repository: a checkout, a sibling worktree or a nested one.
            if re.search(rf"(?i)/{name}(-[\w.-]+)?/(?:[^/]+/)?{re.escape(path)}$", file):
                return True
    return False


def _link(calls: list[dict], sha: str, subject: str, at: datetime, paths: set[str]) -> tuple[str, dict | None]:
    for call in calls:
        if _made_commit(call, sha, subject, at):
            return "commit", call
    before = [c for c in calls if at - EDIT_WINDOW <= c["at"] <= at + COMMIT_SLACK]
    for call in reversed(before):
        if _edits(call, paths):
            return "edit", call
    running = [c for c in before if c["mine"] and at - c["at"] <= COMMIT_SLACK]
    return ("window", running[-1]) if running else ("none", None)


def _tested_after_edit(calls: list[dict], sid: str, at: datetime, paths: set[str]) -> bool | None:
    """Did the session run tests, successfully, between its last edit of the blamed files and the commit?"""
    mine = [c for c in calls if c["sid"] == sid and at - EDIT_WINDOW <= c["at"] <= at + COMMIT_SLACK]
    edited = [i for i, c in enumerate(mine) if _edits(c, paths)]
    if not edited:
        return None
    return any(c["tool_class"] == "shell" and not c["is_error"] and c["at"] <= at + timedelta(minutes=1)
               and any(TEST_COMMAND.search(part) for part in _SEGMENT.split(c["key_arg"] or ""))
               for c in mine[edited[-1] + 1:])


def trace(cfg: Config, repo: Path, name: str | None = None) -> list[dict]:
    repo = Path(repo).resolve()
    calls = _calls(cfg, name or repo.name) if db_path(cfg).exists() else []
    bugs = []
    for fix, subject in _fix_commits(repo):
        lines, files = _blame(repo, fix)
        bug = {"fix": fix, "subject": subject, "introduced": None, "files": [], "evidence": "none",
               "sid": None, "agent": None, "tested_after_edit": None}
        if lines:
            sha = lines.most_common(1)[0][0]
            when, intro_subject = _git(repo, "show", "-s", "--format=%aI%x09%s", sha).strip().split("\t", 1)
            at, paths = _when(when), files[sha]
            evidence, call = _link(calls, sha, intro_subject, at, paths)
            bug.update(introduced=sha, introduced_subject=intro_subject, introduced_at=when, files=sorted(paths), evidence=evidence)
            if call:
                bug.update(sid=call["sid"], agent=call["agent"],
                           tested_after_edit=_tested_after_edit(calls, call["sid"], at, paths))
        bugs.append(bug)
    return bugs


def summarize(bugs: list[dict], history_start: datetime | None = None) -> dict:
    found = [b for b in bugs if b["introduced"]]
    evidence = Counter(b["evidence"] for b in found)
    strong = [b for b in found if b["evidence"] in ("commit", "edit")]
    covered = [b for b in found if history_start and _when(b["introduced_at"]) >= history_start]
    return {"fixes": len(bugs), "introducing_found": len(found), "strong_links": len(strong),
            "introduced_since_history": len(covered),
            "strong_since_history": sum(b in strong for b in covered),
            "evidence": dict(evidence),
            "tested_after_edit": sum(b["tested_after_edit"] is True for b in strong),
            "untested_after_edit": sum(b["tested_after_edit"] is False for b in strong),
            "testing_unknown": sum(b["tested_after_edit"] is None for b in strong),
            # Several fixes can blame one commit, and a few long sessions can hold most links.
            "distinct_introducing": len({b["introduced"] for b in found}),
            "distinct_sessions": len({b["sid"] for b in strong})}


def history_start(cfg: Config) -> datetime | None:
    """The first day with a real body of chats; a few stray older sessions do not count as history."""
    if not db_path(cfg).exists():
        return None
    con = duckdb.connect(str(db_path(cfg)), read_only=True)
    try:
        row = con.execute("SELECT min(day) FROM (SELECT left(started_at, 10) AS day FROM sessions "
                          "WHERE started_at IS NOT NULL GROUP BY 1 HAVING count(*) >= 10)").fetchone()
    finally:
        con.close()
    return _when(row[0]) if row else None
