from __future__ import annotations

from pathlib import Path

from agent_lore.eval.sample import cache_path, load_cache, read_jsonl
from agent_lore.eval.sweep import score_model


def _fmt(value, digits: int = 4) -> str:
    if value is None:
        return ""
    return f"{float(value):.{digits}f}"


def _label_of(row: dict) -> dict:
    if any(key in row for key in ("real_problem", "category", "cost")):
        source = row
    else:
        source = row.get("consensus") or {}
    return {
        "real_problem": source.get("real_problem"),
        "category": source.get("category"),
        "cost": source.get("cost"),
    }


def _render(rows: list[dict], n_labeled: int) -> str:
    headers = ["judge", "auc", "agreement", "brier", "category_acc", "cost_mae", "json_valid", "n_labeled", "balanced_acc", "recall", "specificity"]
    lines = [
        "# Eval score",
        "",
        f"n_labeled: {n_labeled}",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        cells = [
            str(row["judge"]),
            _fmt(row.get("auc")),
            _fmt(row.get("agreement")),
            _fmt(row.get("brier")),
            _fmt(row.get("category_acc")),
            _fmt(row.get("cost_mae")),
            _fmt(row.get("json_valid")),
            str(row["n_labeled"]),
            _fmt(row.get("balanced_acc")),
            _fmt(row.get("recall")),
            _fmt(row.get("specificity")),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def score_cached(evalset: Path, labels: Path, judges: list[str] | None = None, print_fn=print) -> Path:
    """Recompute score_model metrics from the judge cache. Does not call a model."""
    evalset = Path(evalset)
    labels = Path(labels)
    labels_by_id: dict[str, dict] = {}
    for row in read_jsonl(labels):
        labels_by_id[row["id"]] = _label_of(row)
    n_labeled = len(labels_by_id)
    cache = load_cache(cache_path(evalset))
    if judges is None:
        names = sorted({judge for judge, window_id in cache if window_id in labels_by_id})
    else:
        names = list(judges)
    reports = []
    for name in names:
        answers = {}
        ok = 0
        for window_id in labels_by_id:
            record = cache.get((name, window_id))
            if record and record.get("ok"):
                ok += 1
                answers[window_id] = record.get("answers") or {}
        reports.append({
            "judge": name,
            "n_labeled": n_labeled,
            **score_model(answers, labels_by_id, ok, n_labeled),
        })
    reports.sort(key=lambda row: (
        # AUC first (independent of the 0.5 cutoff), then balanced accuracy (real problems are rare);
        # agreement when a label set has one class. AUC covers only answered windows: check json_valid.
        row["auc"] is None,
        -(row["auc"] if row["auc"] is not None else 0.0),
        row["balanced_acc"] is None,
        -(row["balanced_acc"] if row["balanced_acc"] is not None else 0.0),
        row["agreement"] is None,
        -(row["agreement"] if row["agreement"] is not None else 0.0),
        str(row["judge"]),
    ))
    text = _render(reports, n_labeled)
    out = evalset.parent / f"score-{labels.stem}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print_fn(text, end="")
    return out
