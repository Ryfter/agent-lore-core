"""Distillation: train a small local judge on the mixed judge's answers (docs/architecture.md, local mode).

1. `export` (analysis host): sample flag windows plus unflagged controls, skipping every session in the gold
   evalset so the gold test stays unseen.
2. `label` (any machine with the Jev key and a logged-in Grok CLI): Jev answers every window; the Grok CLI
   answers the ones Jev scores at least `escalate_at`, as in mixed mode. Answers go to a cache next to the
   windows, so a stopped run resumes.
3. `dataset`: one chat example per labeled window, the prompt exactly as the local judge sends it and the
   teacher's answer as the JSON reply, split into train and validation by session.

The trained model is evaluated like every other judge (`eval-sweep` on the gold set). Its weights are trained
on private transcripts and can memorize pieces of them: never publish them.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

from agent_lore.config import Config
from agent_lore.eval.sample import PARALLEL_WORKERS, read_jsonl, run_cached, sample_windows
from agent_lore.judge.grokcli import GrokCLIJudge
from agent_lore.judge.jev import JevJudge
from agent_lore.judge.lmstudio import _prompt
from agent_lore.judge.questions import STANDARD_QUESTIONS

FIRST, SECOND = "jev-latest", "grok-cli"
_COST = dict(zip(range(1, 6), ("trivial", "minor", "moderate", "major", "severe"), strict=True))


def export(cfg: Config, n: int, evalsets: list[Path], out: Path | None = None, seed: int = 11) -> Path:
    exclude = frozenset(row["sid"] for path in evalsets for row in read_jsonl(path))
    out = out or cfg.data_dir / "distill" / "windows.jsonl"
    return sample_windows(cfg, n, out, seed, exclude_sids=exclude, max_per_session=5)


def cache_of(windows: Path) -> Path:
    return windows.with_name(windows.stem + "-teacher.jsonl")


def label(windows: Path, escalate_at: float = 0.4, first=None, second=None, workers: int = PARALLEL_WORKERS) -> dict:
    rows = read_jsonl(windows)
    store = cache_of(windows)
    if first is None:
        key = os.environ.get("TYPESAFE_API_KEY")
        if not key:
            raise SystemExit("TYPESAFE_API_KEY is not set")
        first = JevJudge(key)
    second = second or GrokCLIJudge()
    firsts = {r["window_id"]: r for r in run_cached(first, rows, store, workers, judge_key=FIRST)}
    unsure = [row for row in rows if firsts[row["id"]]["ok"]
              and float(firsts[row["id"]]["answers"].get("real_problem") or 0.0) >= escalate_at]
    seconds = run_cached(second, unsure, store, workers, judge_key=SECOND)
    return {"windows": len(rows), "first_ok": sum(r["ok"] for r in firsts.values()),
            "escalated": len(unsure), "second_ok": sum(r["ok"] for r in seconds)}


def _target(first: dict, second: dict | None) -> dict:
    """The teacher's answer in the local judge's JSON schema (real_problem 0-100, cost as a level name).
    A window Jev cleared (no second answer) is "not a problem", as mixed mode decides; its p keeps Jev's ranking."""
    if second is None:
        p = float(first["answers"].get("real_problem") or 0.0)
        return {"real_problem": round(p * 100), "category": "not-a-problem", "cost": "trivial", "root_cause": "none"}
    answers = second["answers"]
    category = answers.get("category") or "not-a-problem"
    root = answers.get("root_cause")
    if not isinstance(root, str) or not root.strip():
        root = "none" if category == "not-a-problem" else "unclear from the excerpt"
    return {"real_problem": round(float(answers.get("real_problem") or 0.0) * 100), "category": category,
            "cost": _COST.get(int(answers.get("cost") or 1), "trivial"), "root_cause": root}


def dataset(windows: Path, out_dir: Path | None = None, escalate_at: float = 0.4, val_share: float = 0.1,
            seed: int = 11) -> dict:
    rows = read_jsonl(windows)
    answers: dict[tuple[str, str], dict] = {}
    for rec in read_jsonl(cache_of(windows)):
        if rec.get("ok"):
            answers[(rec["judge"], rec["window_id"])] = rec
    sids = sorted({row["sid"] for row in rows})
    random.Random(seed).shuffle(sids)
    val_sids = set(sids[: max(1, round(len(sids) * val_share))]) if val_share > 0 else set()
    out_dir = out_dir or windows.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {"train": 0, "val": 0, "skipped": 0}
    files = {name: (out_dir / f"{name}.jsonl").open("w", encoding="utf-8") for name in ("train", "val")}
    try:
        for row in rows:
            first = answers.get((FIRST, row["id"]))
            if first is None:
                counts["skipped"] += 1
                continue
            second = answers.get((SECOND, row["id"]))
            if second is None and float(first["answers"].get("real_problem") or 0.0) >= escalate_at:
                counts["skipped"] += 1  # Jev was unsure and Grok hasn't answered: no reliable label yet
                continue
            target = _target(first, second)
            example = {"messages": [{"role": "user", "content": _prompt(row["window"], STANDARD_QUESTIONS)},
                                    {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)}]}
            split = "val" if row["sid"] in val_sids else "train"
            files[split].write(json.dumps(example, ensure_ascii=False) + "\n")
            counts[split] += 1
    finally:
        for fh in files.values():
            fh.close()
    return {**counts, "out_dir": str(out_dir)}
