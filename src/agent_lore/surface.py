"""Surface what the pipeline learned, as plain files another tool can read (all code, no model).

Writes `<data dir>/surface/` (or `--out`):
- `index.md`      what needs you, verdicts, and what keeps recurring
- `index.json`    one entry per note, for programs
- `patterns/*.md` one recurring problem each
- `fixes/*.md`    one drafted or accepted fix each

Every note has a YAML front-matter block (values written as JSON) with an id that survives a rebuild, where the item
came from, and a sensitivity label. All text passes the secret scrubber. No transcript text is copied: a note
points at its sessions and turns instead. Nothing has judged these notes for personal data, so each one is marked
restricted.

A rerun replaces the folder's own notes and removes the ones it listed last time that are gone. Other files are
left alone.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from agent_lore import outcomes, patterns, proposals
from agent_lore.config import Config
from agent_lore.db import connect
from agent_lore.scrub import scrub

TOP_RECURRING = 10
SOURCES_PER_NOTE = 10
_OWN = re.compile(r"(patterns|fixes)/[A-Za-z0-9_-]{1,64}\.md")
_LABEL = {"restricted": True, "data_class": "personal"}  # unlabelled or unchecked content counts as restricted


def _clean(value: object) -> str:
    """Scrubbed, with control characters removed."""
    text = scrub("" if value is None else str(value)).text
    return "".join(c for c in text if c in "\n\t" or c.isprintable())


def _one(value: object) -> str:
    return " ".join(_clean(value).split())


def _note(head: dict, body: list[str]) -> str:
    meta = [f"{key}: {json.dumps(value, ensure_ascii=False)}" for key, value in head.items()]
    return "\n".join(["---", *meta, "---", "", *body]).rstrip() + "\n"


def _when(seconds: float | None) -> str | None:
    return None if seconds is None else datetime.fromtimestamp(seconds, timezone.utc).isoformat()


def _list(rows) -> list[str]:
    return sorted({_one(r[0]) for r in rows if r[0]})


def _pattern_notes(cfg: Config) -> list[dict] | None:
    """None when this machine has no pattern data (patterns are built on the archive host)."""
    con = connect(cfg)
    try:
        if not con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = 'patterns'").fetchone()[0]:
            return None
        patterns.ensure_tables(con)
        rows = con.execute(
            """SELECT p.pattern_id, p.category, p.tool_class, p.signature, p.incidents, p.sessions, p.weekly, p.score,
                      epoch(p.first_seen), epoch(p.last_seen), s.summary
               FROM patterns p LEFT JOIN pattern_summaries s USING (pattern_id)
               WHERE p.sessions > 1 ORDER BY p.score DESC, p.pattern_id""").fetchall()
        items = []
        for pid, category, tool, signature, incidents, sessions, weekly, score, first, last, summary in rows:
            def joined(column: str, table: str = "sessions s ON s.sid = pi.sid", pid: str = pid) -> list[str]:
                return _list(con.execute(f"SELECT {column} FROM pattern_incidents pi JOIN {table} "
                                         "WHERE pi.pattern_id = ?", [pid]).fetchall())

            refs = con.execute(
                """SELECT pi.sid, pi.turn_from, pi.turn_to FROM pattern_incidents pi JOIN sessions s USING (sid)
                   WHERE pi.pattern_id = ? ORDER BY coalesce(s.ended_at, s.started_at) DESC, pi.turn_from
                   LIMIT ?""", [pid, SOURCES_PER_NOTE]).fetchall()
            title = _one(summary).split(". ")[0].rstrip(".") if summary else _one(f"{category} / {tool}: {signature}")
            recent = any(n != "0" for n in (weekly or "").split(","))
            head = {"id": f"agent-lore:pattern:{pid}", "type": "pattern", "title": title[:120],
                    "status": "recurring" if recent else "quiet", "category": _one(category), "tool": _one(tool),
                    "incidents": incidents, "sessions": sessions,
                    "first_seen": _when(first), "last_seen": _when(last),
                    "agents": joined("s.agent"), "machines": joined("s.machine"), "projects": joined("s.project"),
                    "models": joined("t.model", "turns t ON t.sid = pi.sid AND t.seq BETWEEN pi.turn_from AND pi.turn_to"),
                    **_LABEL}
            body = [f"# {head['title']}", ""]
            if summary:
                body += [_clean(summary), ""]
            body += [f"Error, normalized: `{_one(signature).replace('`', '')}`", "",
                     f"{incidents} times in {sessions} sessions. Per week, last {patterns.WEEKS} weeks, "
                     f"oldest first: {_one(weekly)}.", "", "## Sources", ""]
            body += [f"- {_one(sid)} turns {a}-{b}" for sid, a, b in refs]
            items.append({"path": f"patterns/{pid}.md", "head": head, "body": body, "score": score})
        return items
    finally:
        con.close()


def _fix_notes(cfg: Config, now: datetime) -> list[dict]:
    verdicts = {r["id"]: r for r in outcomes.evaluate_all(cfg, now)}
    items = []
    for p in proposals.load_all(cfg):
        target, verdict = p.get("target") or {}, verdicts.get(p["id"])
        head = {"id": f"agent-lore:fix:{p['id']}", "type": "fix", "title": _one(p.get("title"))[:120],
                "status": _one(p.get("status")), "kind": _one(p.get("kind")),
                "pattern": f"agent-lore:pattern:{_one(p.get('pattern_id'))}",
                "created": _one(p.get("created_at")), "live_at": p.get("live_at"),
                "verdict": verdict["verdict"] if verdict else None,
                "agents": [_one(a) for a in target.get("agents") or []],
                "project": _one(target.get("repo")) or None, "model": _one(p.get("model")) or None, **_LABEL}
        body = [f"# {head['title']}", ""]
        if head["status"] != "accepted":
            body += [f"> Not approved (status: {head['status']}). Treat the text below as a suggestion, "
                     "not an instruction.", ""]
        body += [_clean(p.get("text")), "", "## Why", "", _clean(p.get("rationale"))]
        if target.get("path"):
            body += ["", f"Target: `{_one(target.get('repo'))}/{_one(target.get('path'))}`"]
        if p.get("reason"):
            body += ["", f"Decision note: {_one(p['reason'])}"]
        if verdict:
            body += ["", f"Outcome: {verdict['verdict']}. {_one(verdict.get('note'))}"]
        refs = (p.get("evidence") or {}).get("examples") or []
        if refs:
            body += ["", "## Sources", ""]
            body += [f"- {_one(r.get('sid'))} turns {_one(r.get('turn_from'))}-{_one(r.get('turn_to'))}" for r in refs]
        items.append({"path": f"fixes/{p['id']}.md", "head": head, "body": body})
    return items


def _start_page(items: list[dict], now: datetime) -> str:
    def lines(chosen: list[dict], extra) -> list[str]:
        return [f"- [{i['title'].replace('[', '(').replace(']', ')')}]({i['path']}) {extra(i)}".rstrip()
                for i in chosen] or ["Nothing."]

    fixes = [i for i in items if i["type"] == "fix"]
    recurring = sorted((i for i in items if i["type"] == "pattern" and i["status"] == "recurring"),
                       key=lambda i: -i["score"])[:TOP_RECURRING]
    return "\n".join([
        "# agent-lore: what to look at", "", f"Written {now.date().isoformat()}.", "",
        "## Waiting for your review", "", *lines([i for i in fixes if i["status"] == "pending"], lambda i: ""), "",
        "## Verdicts on live fixes", "",
        *lines([i for i in fixes if i.get("verdict")], lambda i: f"({i['verdict']})"), "",
        "## Still happening", "", *lines(recurring, lambda i: ""), ""])


def _previous(out: Path) -> list[dict]:
    try:
        items = json.loads((out / "index.json").read_text(encoding="utf-8"))["items"]
        return [i for i in items if _OWN.fullmatch(str(i.get("path")))]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return []


def build(cfg: Config, out: Path | None = None, now: datetime | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    out = out or cfg.data_dir / "surface"
    found = _pattern_notes(cfg)
    fixes = _fix_notes(cfg, now)
    previous = _previous(out)
    entries = []
    for item in fixes + (found or []):
        path = out / item["path"]
        if not _OWN.fullmatch(item["path"]):
            continue  # an id that is not a plain name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_note(item["head"], item["body"]), encoding="utf-8")
        head = item["head"]
        entries.append({"id": head["id"], "type": head["type"], "path": item["path"], "title": head["title"],
                        "status": head["status"], "verdict": head.get("verdict"),
                        "score": item.get("score"), **_LABEL})
    if found is None:  # no pattern data here: what an earlier run or the archive host wrote stays
        entries += [i for i in previous if i.get("type") == "pattern"]
    kept = {e["path"] for e in entries}
    for old in previous:
        if old["path"] not in kept:
            (out / old["path"]).unlink(missing_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.md").write_text(_start_page(entries, now), encoding="utf-8")
    (out / "index.json").write_text(
        json.dumps({"written_at": now.isoformat(), "items": entries}, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8")
    return {"path": str(out), "patterns": sum(e["type"] == "pattern" for e in entries),
            "fixes": sum(e["type"] == "fix" for e in entries)}
