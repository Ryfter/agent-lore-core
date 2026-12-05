from __future__ import annotations
import fnmatch
import re
_WT = re.compile(r"^(?P<proj>[^/]+?)/\.claude/worktrees/(?P<wt>[^/]+)")
_SUFFIX_WT = re.compile(r"^(?P<proj>[^/]+?)-worktrees/(?P<wt>[^/]+)")
_SLUG = re.compile(r"-Users-[^-/]+-Dev-(?P<proj>[^/]+)", re.I)
_TMP = re.compile(r"(?i)^(/private)?/(tmp|var/folders)/|/temp/")

def _norm(p: str) -> str:
    return p.replace("\\", "/").rstrip("/")

def excluded_cwd(cwd: str | None, patterns: tuple[str, ...] | list[str]) -> bool:
    """Case-insensitive glob match on the cwd, with Windows separators made forward slashes."""
    if not cwd or not patterns:
        return False
    c = _norm(cwd).lower()
    return any(fnmatch.fnmatchcase(c, _norm(p).lower()) for p in patterns)

def normalize_project(cwd: str | None, dev_roots: list[str]) -> tuple[str, str | None]:
    if not cwd:
        return ("(none)", None)
    c = _norm(cwd)
    for root in dev_roots:
        r = _norm(root)
        if c.lower().startswith(r.lower() + "/"):
            rest = c[len(r) + 1:]
            for rx in (_WT, _SUFFIX_WT):
                if m := rx.match(rest):
                    return (m["proj"], m["wt"])
            return (rest.split("/")[0], None)
    if m := _SLUG.search(c):
        return (m["proj"], None)
    if _TMP.search(c):
        return ("(scratch)", None)
    return ("(none)", None)
