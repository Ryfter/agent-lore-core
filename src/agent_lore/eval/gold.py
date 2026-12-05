from __future__ import annotations

from pathlib import Path

from agent_lore.config import Config
from agent_lore.eval import review as review_mod
from agent_lore.eval.score import score_cached

# Below this many labels the re-rank is noise, so it is not printed.
MIN_LABELS_TO_SCORE = 10


def eval_dir(cfg: Config) -> Path:
    return cfg.data_dir / "eval"


def newest_evalset(cfg: Config) -> Path:
    found = sorted(eval_dir(cfg).glob("evalset-*.jsonl"))
    if not found:
        raise SystemExit(f"no evalset-*.jsonl in {eval_dir(cfg)}; run `agent-lore eval-sample` first")
    return found[-1]


def run_gold(cfg: Config, evalset: Path | None = None, status_only: bool = False,
             input_fn=input, print_fn=print) -> dict:
    """Stable entry point for the gold set: fixed paths, resumable, re-ranks judges on exit."""
    evalset = Path(evalset) if evalset is not None else newest_evalset(cfg)
    gold = evalset.parent / "labels-gold.jsonl"
    reference = evalset.parent / "labels-reference.jsonl"
    if not status_only:
        review_mod.review(evalset, labels=reference if reference.exists() else None, out=gold,
                          input_fn=input_fn, print_fn=print_fn)
        status = review_mod.gold_status(evalset, gold)
        if status["labeled"] >= MIN_LABELS_TO_SCORE:
            print_fn("")
            score_cached(evalset, gold, print_fn=print_fn)
    return review_mod.gold_status(evalset, gold)
