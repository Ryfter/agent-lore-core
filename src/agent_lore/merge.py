"""Tier 3, merging (docs/architecture.md): a model folds near-duplicate patterns together and says what each one is.

Grouping by error signature (patterns.py) splits one problem whenever its wording varies: Claude Code's bash
parser refuses brace expansion and "trailing input" for the same cause, and "(rework)" patterns differ only by
the tool involved. The model sees the top patterns and says which are the same underlying problem, so that one
fix covers them, and writes two sentences on each. Code checks the answer (numbers valid and used once, a single
tool class per group, at most MAX_GROUP) and records it in `pattern_merges`; the best-ranked pattern of a group
is the canonical one. `patterns.build` then counts the aliases' incidents under it, so proposals and outcomes
see one pattern. Merges only ever accumulate; to undo one, delete its row from `pattern_merges`.
"""
from __future__ import annotations

from datetime import datetime, timezone

from agent_lore import patterns
from agent_lore.config import Config
from agent_lore.db import connect
from agent_lore.judge.pipeline import _model_loaded
from agent_lore.proposals import _ask

TOP = 30
MAX_GROUP = 6
SUMMARY_CHARS = 400

_SCHEMA = {"type": "object", "additionalProperties": False,
           "properties": {"groups": {"type": "array", "items": {
               "type": "object", "additionalProperties": False,
               "properties": {"members": {"type": "array", "items": {"type": "integer", "minimum": 0}},
                              "summary": {"type": "string"}},
               "required": ["members", "summary"]}}},
           "required": ["groups"]}


def _prompt(rows: list[tuple]) -> str:
    lines = [f"[{n}] {r[1]} / {r[2]} / {r[7]}: {r[4]} times in {r[5]} sessions: {r[3]}" for n, r in enumerate(rows)]
    return f"""These are recurring problems found in AI coding agents' transcripts. Each line is a pattern:
[number] category / tool / agents: how often: the error, normalized.

{chr(10).join(lines)}

1. Put patterns in the same group only when they are one underlying problem, so that a single fix would cover all
   of them (for example two wordings of the same refusal). Patterns with different causes stay in separate
   groups, even if the tool is the same. When unsure, keep them apart.
2. Every pattern appears in exactly one group; a pattern with no duplicate is a group of its own.
3. For each group write a summary of two sentences: what the agent keeps doing, and why it fails.

Return JSON: groups, a list of {{members: [numbers], summary}}."""


def _ask_groups(cfg: Config, prompt: str) -> dict:
    # Reasoning off: comparing 30 patterns made a thinking Qwen3.8 spend 12-22k tokens and often never answer, while
    # without it the same question takes about 1.5k tokens and groups sensibly; code checks the answer either way.
    return _ask(cfg, prompt, schema=_SCHEMA, name="merge", extra={"max_tokens": 6000, "reasoning_effort": "none"})


def validate(rows: list[tuple], answer: dict) -> list[tuple[list[int], str]]:
    """The model's groups, cleaned: one tool class each, nothing twice; anything left out stands alone."""
    seen: set[int] = set()
    out: list[tuple[list[int], str]] = []
    for group in answer.get("groups") or []:
        members = sorted({m for m in group.get("members") or [] if isinstance(m, int) and 0 <= m < len(rows)} - seen)
        if not members:
            continue
        keep = [m for m in members if rows[m][2] == rows[members[0]][2]][:MAX_GROUP]  # rows run best first
        seen.update(keep)
        out.append((keep, str(group.get("summary") or "").strip()[:SUMMARY_CHARS]))
    out += [([m], "") for m in range(len(rows)) if m not in seen]
    return out


def run(cfg: Config, ask=_ask_groups, now: datetime | None = None, lms=None) -> dict:
    if not cfg.judge_name or not (cfg.draft_model or cfg.judge_model):
        return {"skipped": "no judge or draft model in the config"}
    now = now or datetime.now(timezone.utc)
    con = connect(cfg)
    try:
        patterns.ensure_tables(con)
        rows = patterns.top(con, TOP)
    finally:
        con.close()
    if not rows:
        return {"groups": 0, "merged": 0, "summaries": 0}
    model = cfg.draft_model or cfg.judge_model.removesuffix("+nothink")
    with _model_loaded(cfg, lms, model):
        answer = ask(cfg, _prompt(rows))
    groups = validate(rows, answer)
    merged = summaries = 0
    con = connect(cfg)
    try:
        for members, summary in groups:
            canonical = rows[members[0]][0]
            for m in members[1:]:
                alias = rows[m][0]
                con.execute("UPDATE pattern_merges SET canonical_id = ? WHERE canonical_id = ?", [canonical, alias])
                con.execute("INSERT OR REPLACE INTO pattern_merges VALUES (?, ?, ?, ?)", [alias, canonical, model, now])
                merged += 1
            if summary:
                con.execute("INSERT OR REPLACE INTO pattern_summaries VALUES (?, ?, ?, ?)",
                            [canonical, summary, model, now])
                summaries += 1
    finally:
        con.close()
    built = patterns.build(cfg, now)
    return {"groups": len(groups), "merged": merged, "summaries": summaries, "patterns": built.get("patterns")}
