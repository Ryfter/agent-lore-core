"""Tier 3, proposals (docs/architecture.md): a model drafts one instruction fix for a costly repeating pattern.

Code decides everything it can:
- **Which patterns:** the top ones by score (`patterns.top`), at most `proposals_per_week`, skipping any pattern
  that already has a proposal (pending, accepted, deferred or rejected), so a rejection is never re-proposed.
- **Where a fix may go:** `candidates()` lists only files the pattern's agents actually load: the global rule
  locations in `rule_targets` (config), and each project's instruction file as that agent resolves it (Claude
  Code reads CLAUDE.md, or AGENTS.md when CLAUDE.md is missing or only points to it). The model picks one by
  number; a pick outside the list is refused.
- **The diff:** built at review time against the file as it is then, from the model's title and text. The model
  never writes a diff.

The model writes the rule text and a rationale. Proposals are JSON files in `<data_dir>/proposals/`, so a
producer can review them after `review --fetch` copies them from the archive host.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import re
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx

from agent_lore import patterns
from agent_lore.config import Config
from agent_lore.db import connect
from agent_lore.detect import build_window
from agent_lore.judge.lmstudio import _extract_json, _message_text, _post
from agent_lore.judge.pipeline import THINK_MAX_TOKENS, TIMEOUT_S, _model_loaded

EXAMPLES = 4
EXAMPLE_CHARS = 2500
_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{1,60}\.md$")


@dataclass(frozen=True)
class Target:
    repo: str          # project name under a dev root
    path: str          # inside the repo; ends with "/" for a folder of rule files (a new file goes there)
    scope: str         # "global" or "project"
    agents: tuple[str, ...]


def proposals_dir(cfg: Config) -> Path:
    return cfg.data_dir / "proposals"


def load_all(cfg: Config) -> list[dict]:
    folder = proposals_dir(cfg)
    if not folder.is_dir():
        return []
    return sorted((json.loads(p.read_text(encoding="utf-8")) for p in folder.glob("*.json")),
                  key=lambda p: p["created_at"])


def save(cfg: Config, proposal: dict) -> Path:
    folder = proposals_dir(cfg)
    folder.mkdir(parents=True, exist_ok=True)
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", str(proposal["id"])):
        raise ValueError(f"unsafe proposal id: {proposal['id']!r}")
    path = folder / f"{proposal['id']}.json"
    path.write_text(json.dumps(proposal, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def find_repo(cfg: Config, name: str) -> Path | None:
    for root in cfg.dev_roots:
        base = Path(root).expanduser()
        if not base.is_dir():
            continue
        for child in base.iterdir():
            if child.is_dir() and child.name.lower() == name.lower():
                return child
    return None


def _points_to_agents(path: Path) -> bool:
    return path.is_file() and "@AGENTS.md" in path.read_text(encoding="utf-8", errors="replace")


def _project_file(repo: Path, agent: str) -> str:
    """The instruction file this agent loads in this repo (it may not exist yet)."""
    own = {"claude_code": "CLAUDE.md", "gemini": "GEMINI.md"}.get(agent)
    if own is None:
        return "AGENTS.md"  # Codex, Cursor, Grok, Kiro
    if (repo / own).is_file() and not _points_to_agents(repo / own):
        return own
    return "AGENTS.md" if (repo / "AGENTS.md").is_file() or (repo / own).is_file() else own


def candidates(cfg: Config, agents: list[str], projects: list[str]) -> list[Target]:
    found: dict[tuple[str, str], set[str]] = {}
    scopes: dict[tuple[str, str], str] = {}
    for spec in cfg.rule_targets:
        if spec.get("agent") not in agents:
            continue
        repo = find_repo(cfg, spec["repo"])
        if repo is None:
            continue
        path = spec["path"]
        keys = [(spec["repo"], path)]
        if path.endswith("/") and (repo / path).is_dir():  # a rules folder: each file, or a new one
            keys += [(spec["repo"], path + f.name) for f in sorted((repo / path).glob("*.md")) if f.name != "TEMPLATE.md"]
        for key in keys:
            found.setdefault(key, set()).add(spec["agent"])
            scopes[key] = "global"
    for project in projects[:3]:
        repo = find_repo(cfg, project)
        if repo is None:
            continue
        for agent in agents:
            key = (repo.name, _project_file(repo, agent))
            found.setdefault(key, set()).add(agent)
            scopes.setdefault(key, "project")
    return [Target(repo, path, scopes[(repo, path)], tuple(sorted(found[(repo, path)])))
            for repo, path in sorted(found, key=lambda k: (scopes[k] != "global", k))]


def _describe(cfg: Config, targets: list[Target]) -> str:
    lines = []
    for n, t in enumerate(targets):
        repo = find_repo(cfg, t.repo)
        where = f"{t.repo}/{t.path}"
        if t.path.endswith("/"):
            note = "folder: a NEW rule file goes here (give file_name)"
        elif repo is not None and (repo / t.path).is_file():
            heads = [ln.strip() for ln in (repo / t.path).read_text(encoding="utf-8", errors="replace").splitlines()
                     if ln.startswith("#")][:8]
            note = "existing file; append a section. Headings: " + " | ".join(heads)
        else:
            note = "file does not exist yet; it would be created"
        lines.append(f"[{n}] {where} ({t.scope}, loaded by {', '.join(t.agents)}): {note}")
    return "\n".join(lines)


_SCHEMA = {"type": "object", "additionalProperties": False,
           "properties": {"kind": {"type": "string", "enum": ["rule", "design"]},
                          "target": {"type": "integer", "minimum": 0},
                          "file_name": {"type": "string"},
                          "title": {"type": "string"},
                          "text": {"type": "string"},
                          "rationale": {"type": "string"},
                          "target_reduction": {"type": "integer", "minimum": 10, "maximum": 100}},
           "required": ["kind", "target", "file_name", "title", "text", "rationale", "target_reduction"]}


def _also(pattern: dict) -> str:
    out = ""
    if pattern.get("aliases"):
        out += f"\n- the same problem also appears worded as: {pattern['aliases']}"
    if pattern.get("summary"):
        out += f"\n- in short: {pattern['summary']}"
    return out


def _tried(prior: dict | None) -> str:
    if not prior:
        return ""
    return (f"\nA fix for this problem is already in place and the numbers did not improve: \"{prior['title']}\": "
            f"{prior['text']}\nDo not repeat it. Say in your rationale why it was not enough and write something "
            "different (stronger, earlier in the agent's path, or aimed at a different file).\n")


def _prompt(pattern: dict, examples: list[str], menu: str, prior: dict | None = None) -> str:
    return f"""You improve the instructions that AI coding agents load, so that a recurring problem stops.

The problem (found in the agents' own transcripts, confirmed by a judge):
- category: {pattern['category']}; tool: {pattern['tool_class']}; rule that flagged it: {pattern['rules']}
- error, normalized: {pattern['signature']}{_also(pattern)}
- {pattern['incidents']} times in {pattern['sessions']} sessions; agents: {pattern['agents']}
- projects: {pattern['project_list']}
- per week, last 4 weeks (oldest first): {pattern['weekly']}

{_tried(prior)}
Examples (excerpts; [n] is the turn number):
{chr(10).join(f"--- example {i + 1} ---{chr(10)}{e}" for i, e in enumerate(examples))}

Where the fix may go (pick ONE by number; nothing else is allowed):
{menu}

Choose the kind of fix.
- kind "rule": one short instruction section (at most 12 lines of Markdown) that would have prevented these
  examples. Say what to do instead, concretely, and why in one sentence. Imperative voice, no preamble. Fix the
  cause seen in the examples. Prefer a global location when the problem spans projects, a project file when it is
  specific to one. Do not repeat a rule that the listed headings show already exists; extend that file instead.
- kind "design": use this when an instruction cannot fix it: the agent repeats the action even though a guard
  already blocked it and said what to do, or a tool, hook or setting is the thing at fault, or a small hook or
  tool would stop it cleanly. text is then a plain description for the owner (at most 15 lines): what to change,
  where, how it behaves, how to test it. It is never applied automatically; the owner builds it.

Return JSON: kind, target (the number from the list; 0 for a design), file_name (a new kebab-case .md name when
the target is a folder, else ""), title (a short heading), text (the section body or the design, without the
heading), rationale (two sentences for the reviewer), target_reduction (percent drop in this pattern you
expect, 10-100)."""


def _ask(cfg: Config, prompt: str, http: httpx.Client | None = None, schema: dict | None = None,
         name: str = "proposal", extra: dict | None = None) -> dict:
    model = cfg.draft_model or cfg.judge_model.removesuffix("+nothink")
    body = {"model": model, "temperature": 0.2, "max_tokens": THINK_MAX_TOKENS,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_schema", "json_schema": {"name": name, "strict": True,
                                                                       "schema": schema or _SCHEMA}}}
    body.update(extra or {})
    url = cfg.lmstudio_url.rstrip("/") + "/chat/completions"
    resp = _post(http, TIMEOUT_S, url, body, {})
    resp.raise_for_status()
    data = resp.json()
    choice = data["choices"][0]
    try:
        answer = _extract_json(_message_text(choice["message"]))
    except json.JSONDecodeError as exc:  # a thinking model that spends its budget returns no content
        raise ValueError(f"no JSON answer (finish_reason={choice.get('finish_reason')})") from exc
    if not isinstance(answer, dict):
        raise ValueError(f"expected an object (finish_reason={choice.get('finish_reason')})")
    return {**answer, "_model": data.get("model") or model}


def _pattern(con, pattern_id: str) -> dict | None:
    row = con.execute(
        """SELECT p.pattern_id, p.category, p.tool_class, p.signature, p.incidents, p.sessions, p.project_list,
                  p.agents, p.rules, p.weekly, p.score, p.aliases, s.summary
           FROM patterns p LEFT JOIN pattern_summaries s USING (pattern_id) WHERE p.pattern_id = ?""",
        [pattern_id]).fetchone()
    if row is None:
        return None
    keys = ("pattern_id", "category", "tool_class", "signature", "incidents", "sessions", "project_list", "agents",
            "rules", "weekly", "score", "aliases", "summary")
    return dict(zip(keys, row, strict=True))


def _examples(con, pattern_id: str) -> list[tuple[str, int, int]]:
    """One incident from each of the most recent sessions."""
    return con.execute(
        """SELECT p.sid, p.turn_from, p.turn_to FROM pattern_incidents p JOIN sessions s USING (sid)
           WHERE p.pattern_id = ?
           QUALIFY row_number() OVER (PARTITION BY p.sid ORDER BY p.turn_from) = 1
           ORDER BY coalesce(s.ended_at, s.started_at) DESC LIMIT ?""", [pattern_id, EXAMPLES]).fetchall()


def draft(cfg: Config, pattern_id: str, ask=_ask, now: datetime | None = None, prior: dict | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    con = connect(cfg)
    try:
        pattern = _pattern(con, pattern_id)
        if pattern is None:
            raise ValueError(f"no pattern {pattern_id} (run `agent-lore patterns`)")
        refs = _examples(con, pattern_id)
        examples = [build_window(con, sid, a, b)[:EXAMPLE_CHARS] for sid, a, b in refs]
        # A project with no sessions lately (archived, abandoned) is no place for a fix.
        active = {p for (p,) in con.execute(
            "SELECT DISTINCT project FROM sessions WHERE TRY_CAST(coalesce(ended_at, started_at) AS TIMESTAMPTZ) >= ?",
            [now - timedelta(weeks=patterns.WEEKS)]).fetchall()}
    finally:
        con.close()
    agents = [a.strip() for a in pattern["agents"].split(",") if a.strip()]
    projects = [p.rsplit(" ", 1)[0] for p in pattern["project_list"].split(", ")
                if p and not p.startswith("(") and p.rsplit(" ", 1)[0] in active]
    targets = candidates(cfg, agents, projects)
    menu = _describe(cfg, targets) if targets else "(no instruction file is available here; use kind design)"
    started = time.perf_counter()
    answer = ask(cfg, _prompt(pattern, examples, menu, prior))
    kind = answer.get("kind") or "rule"
    if kind not in ("rule", "design"):
        raise ValueError(f"the model chose kind {kind!r}")
    if kind == "design":
        target = Target(repo="", path="", scope="design", agents=tuple(agents))  # nothing to write to
        path = ""
    else:
        if not targets:
            raise ValueError(f"no instruction file found for agents {agents} (set rule_targets, check dev_roots)")
        index = answer.get("target")
        if not isinstance(index, int) or not 0 <= index < len(targets):
            raise ValueError(f"the model picked target {index!r}, not one of 0..{len(targets) - 1}")
        target = targets[index]
        path = target.path
        if path.endswith("/"):
            name = str(answer.get("file_name") or "").strip().lower()
            if not _NAME.match(name):
                raise ValueError(f"bad file_name for a new rule file: {name!r}")
            path += name
    proposal = {
        "id": hashlib.sha256(f"{pattern_id}|{now.isoformat()}".encode()).hexdigest()[:10],
        "pattern_id": pattern_id, "created_at": now.isoformat(), "status": "pending", "reason": "", "kind": kind,
        "target": {"repo": target.repo, "path": path, "scope": target.scope, "agents": list(target.agents)},
        "title": str(answer["title"]).strip().lstrip("#").strip(), "text": str(answer["text"]).strip(),
        "rationale": str(answer["rationale"]).strip(),
        "evidence": {k: pattern[k] for k in ("category", "tool_class", "signature", "incidents", "sessions",
                                             "project_list", "agents", "rules", "weekly")}
                    | {"examples": [{"sid": s, "turn_from": a, "turn_to": b} for s, a, b in refs]},
        "success_check": {"pattern_id": pattern_id, "rules": pattern["rules"], "weekly_before": pattern["weekly"],
                          "target_reduction": int(answer.get("target_reduction") or 50)},
        "model": answer.get("_model", ""), "draft_s": round(time.perf_counter() - started, 1),
        **({"supersedes": prior["id"]} if prior else {}),
        "candidates": [asdict(t) for t in targets],
    }
    save(cfg, proposal)
    return proposal


DEFER_DAYS = 28   # a deferred proposal comes back to pending after this long
RETRY_DAYS = 28   # a fix is judged a failure only after it has been live this long


def revive(cfg: Config, now: datetime) -> list[str]:
    """Deferred proposals older than DEFER_DAYS go back to pending so they are not forgotten."""
    back = []
    for p in load_all(cfg):
        if p["status"] == "deferred" and datetime.fromisoformat(p.get("decided_at") or p["created_at"]) <= now - timedelta(days=DEFER_DAYS):
            p["status"] = "pending"
            save(cfg, p)
            back.append(p["id"])
    return back


def _failed(cfg: Config, con, proposal: dict, now: datetime) -> bool:
    if proposal["status"] != "accepted" or not proposal.get("live_at"):
        return False
    if now - datetime.fromisoformat(proposal["live_at"]) < timedelta(days=RETRY_DAYS):
        return False
    from agent_lore import outcomes  # late: outcomes imports this module
    return outcomes.evaluate(cfg, con, proposal, now)["verdict"] == "didn't work"


def propose(cfg: Config, pattern_id: str | None = None, ask=_ask, now: datetime | None = None, lms=None) -> dict:
    if not (cfg.draft_model or cfg.judge_model):
        return {"drafted": [], "errors": [], "skipped": "no draft_model or judge_model"}
    now = now or datetime.now(timezone.utc)
    revive(cfg, now)
    existing = load_all(cfg)
    priors: dict[str, dict] = {}
    if pattern_id:
        todo = [pattern_id]
    else:
        week = sum(datetime.fromisoformat(p["created_at"]) >= now - timedelta(days=7) for p in existing)
        room = max(0, cfg.proposals_per_week - week)
        con = connect(cfg)
        try:
            taken = set()
            folded = patterns.merges(con)
            latest = {folded.get(p["pattern_id"], p["pattern_id"]): p for p in existing}
            for pid, last in latest.items():  # the latest proposal per pattern (a merged-away one counts for its canonical)
                if _failed(cfg, con, last, now):
                    priors[pid] = last  # its fix is live and the pattern did not drop: try another
                else:
                    taken.add(pid)
            todo = [row[0] for row in patterns.top(con, 50, recent=True) if row[0] not in taken][:room]
        finally:
            con.close()
    made, errors = [], []
    if not todo:
        return {"drafted": made, "errors": errors}
    # The weekly run calls this right after the judge has unloaded its model; loaded on demand instead, LM Studio
    # would give it a default context too small for a draft. Same judge_load switch and context as the judge.
    try:
        with _model_loaded(cfg, lms, cfg.draft_model or cfg.judge_model.removesuffix("+nothink")):
            for pid in todo:
                try:
                    made.append(draft(cfg, pid, ask=ask, now=now, prior=priors.get(pid))["id"])
                except Exception as exc:  # one bad draft doesn't stop the others
                    errors.append(f"{pid}: {type(exc).__name__}: {exc}"[:300])
    except (RuntimeError, OSError, ValueError, subprocess.TimeoutExpired) as exc:
        errors.append(f"loading the draft model: {exc}"[:300])
    return {"drafted": made, "errors": errors}


def new_content(proposal: dict, current: str | None) -> str:
    section = f"## {proposal['title']}\n\n{proposal['text']}\n"
    if current is None:
        return f"# {proposal['title']}\n\n{proposal['text']}\n"
    return current.rstrip("\n") + "\n\n" + section


def diff(proposal: dict, current: str | None) -> str:
    path = proposal["target"]["path"]
    before = (current or "").splitlines(keepends=True)
    after = new_content(proposal, current).splitlines(keepends=True)
    return "".join(difflib.unified_diff(before, after, "/dev/null" if current is None else f"a/{path}", f"b/{path}"))
