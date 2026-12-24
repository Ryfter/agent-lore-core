from __future__ import annotations

import json
import shutil

from agent_lore.scrub import printable
from datetime import datetime, timezone
from pathlib import Path

from agent_lore.eval.sample import read_jsonl
from agent_lore.judge.questions import CATEGORIES, CATEGORY_CRITERIA

_CLEAR = "\x1b[2J\x1b[H"
_PROBLEM = "Real problem? [y]es/[n]o/[s]kip/[b]ack/[q]uit "
_MORE = "-- more (Enter) -- "
_COSTS = ("trivial", "minor", "moderate", "major", "severe")


def _screen_height() -> int:
    return max(1, shutil.get_terminal_size(fallback=(80, 24)).lines)


def _show_window(print_fn, input_fn, header: str, window: str, height: int) -> None:
    lines = printable(window).splitlines() or [""]
    if len(lines) <= height:
        print_fn(_CLEAR)
        print_fn(header)
        print_fn("\n".join(lines))
        return
    # Header and the Enter prompt each take a row; the page is the rest.
    page = max(1, height - 2)
    start = 0
    while start < len(lines):
        print_fn(_CLEAR)
        print_fn(header)
        print_fn("\n".join(lines[start:start + page]))
        start += page
        if start < len(lines):
            input_fn(_MORE)


def _ask_category(input_fn, print_fn) -> str:
    print_fn("Category?")
    for number, name in enumerate(CATEGORIES, start=1):
        print_fn(f"  {number} {name}: {CATEGORY_CRITERIA[name]}")
    while True:
        raw = input_fn("Category number: ").strip()
        if raw.isdigit() and 1 <= int(raw) <= len(CATEGORIES):
            return CATEGORIES[int(raw) - 1]


def _ask_cost(input_fn, print_fn) -> int:
    print_fn("Cost: " + ", ".join(f"{number} {name}" for number, name in enumerate(_COSTS, start=1)))
    while True:
        raw = input_fn("Cost 1-5: ").strip()
        if raw.isdigit() and 1 <= int(raw) <= 5:
            return int(raw)


def _gold_latest(path: Path) -> dict[str, dict]:
    """Latest gold row per id. The file is append-only, so a relabel is a later row."""
    latest: dict[str, dict] = {}
    if not path.exists():
        return latest
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            latest[row["id"]] = row
    return latest


def _gold_ids(path: Path) -> set[str]:
    return set(_gold_latest(path))


def gold_status(evalset: Path, gold: Path) -> dict:
    """Progress of the gold set against one evalset. Counts only ids in the evalset."""
    ids = {row["id"] for row in read_jsonl(Path(evalset))}
    latest = {key: row for key, row in _gold_latest(Path(gold)).items() if key in ids}
    real = sum(1 for row in latest.values() if row.get("real_problem") == 1.0)
    return {
        "evalset": str(evalset),
        "gold": str(gold),
        "total": len(ids),
        "labeled": len(latest),
        "real": real,
        "not_real": len(latest) - real,
        "remaining": len(ids) - len(latest),
    }


def _append_gold(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(row, ensure_ascii=False) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()


def review(evalset: Path, labels: Path | None = None, out: Path | None = None,
           input_fn=input, print_fn=print, height_fn=None) -> Path:
    """Blind human labeler. Model answers are never printed."""
    evalset = Path(evalset)
    destination = Path(out) if out is not None else evalset.parent / "labels-gold.jsonl"
    rows = read_jsonl(evalset)
    disputed: set[str] = set()
    if labels is not None:
        for row in read_jsonl(labels):
            if (row.get("consensus") or {}).get("disputed"):
                disputed.add(row["id"])
    ordered = [row for row in rows if row["id"] in disputed]
    ordered.extend(row for row in rows if row["id"] not in disputed)
    done = _gold_ids(destination)
    pending = [row for row in ordered if row["id"] not in done]
    height_of = height_fn or _screen_height
    total = len(pending)
    history: list[int] = []
    position = 0
    while position < total:
        row = pending[position]
        header = f"{position + 1}/{total}  rule={row.get('rule', '')}  (gold so far: {len(_gold_ids(destination))})"
        _show_window(print_fn, input_fn, header, str(row.get("window") or ""), height_of())
        while True:
            answer = input_fn(_PROBLEM).strip().lower()
            if answer in {"q", "quit"}:
                return destination
            if answer in {"b", "back"}:
                if not history:
                    print_fn("Nothing to go back to in this session.")
                    continue
                # Re-show the previous window; the new answer is appended and wins over the old one.
                position = history.pop()
                break
            if answer in {"s", "skip"}:
                history.append(position)
                position += 1
                break
            if answer in {"n", "no"}:
                _append_gold(destination, _gold_row(row["id"], 0.0, "not-a-problem", 1))
            elif answer in {"y", "yes"}:
                category = _ask_category(input_fn, print_fn)
                cost = _ask_cost(input_fn, print_fn)
                _append_gold(destination, _gold_row(row["id"], 1.0, category, cost))
            else:
                print_fn("Enter y, n, s, b, or q.")
                continue
            history.append(position)
            position += 1
            break
    return destination


def _gold_row(window_id: str, real_problem: float, category: str, cost: int) -> dict:
    return {
        "id": window_id,
        "real_problem": real_problem,
        "category": category,
        "cost": cost,
        "labeled_at": datetime.now(timezone.utc).isoformat(),
    }
