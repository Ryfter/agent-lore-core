from __future__ import annotations

import json
import math
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from agent_lore.config import Config
from agent_lore.eval.sample import (
    OPENROUTER_URL,
    PARALLEL_WORKERS,
    cache_path,
    read_jsonl,
    run_cached,
)
from agent_lore.judge.jev import JevJudge
from agent_lore.judge.lmstudio import LMStudioJudge
from agent_lore.judge.pipeline import CONTEXT_TOKENS, TIMEOUT_S, request_extra

_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_SIZE = re.compile(r"(\d+(?:\.\d+)?)\s*(TB|GB|MB|KB|B)\b", re.I)
_UNIT = {"B": 1, "KB": 1000, "MB": 1000**2, "GB": 1000**3, "TB": 1000**4}
_GIB = 1024**3

def _lms(*args: str) -> str:
    proc = subprocess.run(["lms", *args], check=False, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=900)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(err or f"lms exited {proc.returncode}")
    return proc.stdout

def _json_blob(raw: str):
    start = next((i for i, ch in enumerate(raw) if ch in "[{"), None)
    if start is None:
        raise ValueError("no json")
    return json.loads(raw[start:])

def _models(data) -> list[dict]:
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    if isinstance(data, dict):
        for key in ("models", "data"):
            if isinstance(data.get(key), list):
                return [item for item in data[key] if isinstance(item, dict)]
        return [data]
    return []

def _match(models: list[dict], identifier: str) -> dict | None:
    for model in models:
        if (model.get("identifier") or model.get("id")) == identifier:
            return model
    return None

def memory_from_json(raw: str, identifier: str = "judge-under-test") -> float | None:
    chosen = _match(_models(_json_blob(raw)), identifier)
    if chosen is None:
        return None
    size = chosen.get("sizeBytes", chosen.get("memoryBytes"))
    if isinstance(size, (int, float)):
        return float(size) / _GIB
    return None

def memory_from_text(raw: str, identifier: str = "judge-under-test") -> float | None:
    text = _ANSI.sub("", raw)
    for line in text.splitlines():
        if identifier not in line:
            continue
        match = _SIZE.search(line)
        if not match:
            continue
        return float(match.group(1)) * _UNIT[match.group(2).upper()] / _GIB
    return None

def estimate_memory(lms=_lms, identifier: str = "judge-under-test") -> float | None:
    raw = None
    try:
        raw = lms("ps", "--json")
    except Exception:
        raw = None
    if raw:
        try:
            gib = memory_from_json(raw, identifier)
        except (ValueError, json.JSONDecodeError, TypeError):
            gib = None
        if gib is not None:
            return gib
    try:
        text = lms("ps")
    except Exception:
        return None
    return memory_from_text(text, identifier)

def score_model(answers: dict, labels: dict, ok_count: int, total: int) -> dict:
    json_valid = (ok_count / total) if total else 0.0
    agree_n = agree_d = 0
    tp = fn = tn = fp = 0
    brier_s = 0.0
    cat_hit = cat_d = 0
    cost_s = 0.0
    cost_d = 0
    pos: list[float] = []
    neg: list[float] = []
    for key in set(answers) & set(labels):
        pred = answers.get(key) or {}
        gold = labels.get(key) or {}
        if _num(pred.get("real_problem")) and _num(gold.get("real_problem")):
            left = float(pred["real_problem"])
            right = float(gold["real_problem"])
            agree_d += 1
            brier_s += (left - right) ** 2
            if (left >= 0.5) == (right >= 0.5):
                agree_n += 1
            (pos if right >= 0.5 else neg).append(left)
            if right >= 0.5:
                tp, fn = tp + (left >= 0.5), fn + (left < 0.5)
            else:
                tn, fp = tn + (left < 0.5), fp + (left >= 0.5)
        if gold.get("category") is not None:
            cat_d += 1
            if pred.get("category") == gold.get("category"):
                cat_hit += 1
        if gold.get("cost") is not None and _num(pred.get("cost")) and _num(gold.get("cost")):
            cost_d += 1
            cost_s += abs(float(pred["cost"]) - float(gold["cost"]))
    # Real problems are rare, so raw agreement rewards always saying "no".
    recall = None if tp + fn == 0 else tp / (tp + fn)
    specificity = None if tn + fp == 0 else tn / (tn + fp)
    balanced = None if recall is None or specificity is None else (recall + specificity) / 2
    # AUC: how well the judge's probability ranks real problems above non-problems, whatever the cutoff.
    # Some judges rank well but rarely say more than 0.5.
    auc = None if not pos or not neg else sum(
        1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg) / (len(pos) * len(neg))
    return {
        "auc": auc,
        "balanced_acc": balanced,
        "recall": recall,
        "specificity": specificity,
        "agreement": None if agree_d == 0 else agree_n / agree_d,
        "brier": None if agree_d == 0 else brier_s / agree_d,
        "category_acc": None if cat_d == 0 else cat_hit / cat_d,
        "cost_mae": None if cost_d == 0 else cost_s / cost_d,
        "json_valid": json_valid,
    }

def recommend(rows: list[dict]) -> str | None:
    """Smallest loaded model within 0.03 balanced accuracy of the best judge that is at least 0.98 valid JSON."""
    metric = "balanced_acc" if any(row.get("balanced_acc") is not None for row in rows) else "agreement"
    eligible = [
        row for row in rows
        if row.get(metric) is not None and row.get("json_valid") is not None and float(row["json_valid"]) >= 0.98
    ]
    if not eligible:
        return None
    best = max(float(row[metric]) for row in eligible)
    band = [row for row in eligible if float(row[metric]) >= best - 0.03]

    def sort_key(row: dict):
        memory = row.get("memory_gib")
        memory_key = float("inf") if memory is None else float(memory)
        return (memory_key, -float(row[metric]), str(row.get("judge")))

    band.sort(key=sort_key)
    return str(band[0]["judge"])

def _num(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)

def _p95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return ordered[min(index, len(ordered) - 1)]

def _failure(judge: str, row: dict, error: str) -> dict:
    return {
        "judge": judge,
        "window_id": row["id"],
        "ok": False,
        "answers": {},
        "error": error,
        "latency_s": 0.0,
        "model": judge,
        "prompt_tokens": None,
    }

def _metrics(judge: str, records: list[dict], labels_by_id: dict, memory: float | None) -> dict:
    answers = {}
    ok = 0
    latencies = []
    for record in records:
        latencies.append(float(record.get("latency_s") or 0.0))
        if record.get("ok"):
            ok += 1
            answers[record["window_id"]] = record.get("answers") or {}
    scored = score_model(answers, labels_by_id, ok, len(records))
    return {
        "judge": judge,
        **scored,
        "mean_latency_s": (sum(latencies) / len(latencies)) if latencies else None,
        "p95_latency_s": _p95(latencies),
        "memory_gib": memory,
    }

def _run_local(cfg: Config, spec: str, rows: list[dict], labels_by_id: dict, store: Path) -> dict:
    key = spec[len("lms:"):]
    # "+nothink" suffix: same model with reasoning disabled (LM Studio honors reasoning_effort="none";
    # thinking models otherwise exhaust the token budget before answering).
    nothink = key.endswith("+nothink")
    key = key.removesuffix("+nothink")
    loaded = False
    memory = None
    records: list[dict] | None = None
    try:
        # ~5k-token windows plus room for reasoning models to think before answering (pipeline.CONTEXT_TOKENS).
        # Single slot (no --parallel): parallel slots split the context and multiply KV cache.
        _lms("load", key, "-c", str(CONTEXT_TOKENS), "--gpu", "max", "--parallel", "1", "-y", "--identifier", "judge-under-test")
        loaded = True
        try:
            memory = estimate_memory(_lms)
        except Exception:
            memory = None
        judge = LMStudioJudge(cfg.lmstudio_url, "judge-under-test", timeout_s=TIMEOUT_S, extra_body=request_extra(nothink))
        records = run_cached(judge, rows, store, workers=1, judge_key=spec)
    except Exception as exc:
        records = [_failure(spec, row, f"{type(exc).__name__}: {exc}") for row in rows]
    finally:
        if loaded:
            try:
                _lms("unload", "judge-under-test")
            except Exception:
                pass
    return _metrics(spec, records or [], labels_by_id, memory)

def _run_openrouter(spec: str, rows: list[dict], labels_by_id: dict, store: Path) -> dict:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        records = [_failure(spec, row, "OPENROUTER_API_KEY is not set") for row in rows]
        return _metrics(spec, records, labels_by_id, None)
    http = httpx_client()
    try:
        judge = LMStudioJudge(OPENROUTER_URL, spec, api_key=key, http=http)
        records = run_cached(judge, rows, store, PARALLEL_WORKERS, judge_key=spec)
    finally:
        http.close()
    return _metrics(spec, records, labels_by_id, None)

def _run_jev(rows: list[dict], labels_by_id: dict, store: Path) -> dict:
    key = os.environ.get("TYPESAFE_API_KEY")
    name = "jev-latest"
    if not key:
        records = [_failure(name, row, "TYPESAFE_API_KEY is not set") for row in rows]
        return _metrics(name, records, labels_by_id, None)
    judge = JevJudge(key)
    records = run_cached(judge, rows, store, PARALLEL_WORKERS, judge_key=judge.name)
    return _metrics(judge.name, records, labels_by_id, None)

def _label_of(row: dict) -> dict:
    from agent_lore.eval.score import _label_of as label_of  # gold labels are flat, reference labels nest "consensus"
    return label_of(row)


def httpx_client():
    import httpx
    return httpx.Client(timeout=180, limits=httpx.Limits(max_connections=8))

def sweep(cfg: Config, models: list[str], evalset: Path, labels: Path, jev: bool = False) -> Path:
    rows = read_jsonl(evalset)
    label_rows = read_jsonl(labels)
    labels_by_id = {row["id"]: _label_of(row) for row in label_rows}
    disputed = sum(1 for row in label_rows if (row.get("consensus") or {}).get("disputed"))
    store = cache_path(evalset)
    reports = []
    for spec in models:
        if spec.startswith("lms:"):
            reports.append(_run_local(cfg, spec, rows, labels_by_id, store))
        else:
            reports.append(_run_openrouter(spec, rows, labels_by_id, store))
    if jev:
        reports.append(_run_jev(rows, labels_by_id, store))
    chosen = recommend(reports)
    for row in reports:
        row["recommended"] = row["judge"] == chosen
    day = datetime.now(timezone.utc).strftime("%Y%m%d")
    out = cfg.data_dir / "eval" / f"sweep-{day}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(_render(reports, disputed, chosen), encoding="utf-8")
    out.with_suffix(".jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in reports),
        encoding="utf-8",
    )
    return out

def _fmt(value, digits: int = 4) -> str:
    if value is None:
        return ""
    return f"{float(value):.{digits}f}"

def _render(reports: list[dict], disputed: int, chosen: str | None) -> str:
    headers = [
        "judge", "json_valid", "agreement", "brier", "category_acc", "cost_mae",
        "mean_latency_s", "p95_latency_s", "memory_gib", "recommended",
    ]
    lines = [
        "# Judge sweep",
        "",
        f"Disputed reference items: {disputed}",
        "",
        f"Recommended: {chosen or 'none'}",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in reports:
        cells = [
            str(row["judge"]),
            _fmt(row.get("json_valid")),
            _fmt(row.get("agreement")),
            _fmt(row.get("brier")),
            _fmt(row.get("category_acc")),
            _fmt(row.get("cost_mae")),
            _fmt(row.get("mean_latency_s")),
            _fmt(row.get("p95_latency_s")),
            _fmt(row.get("memory_gib"), 3),
            "yes" if row.get("recommended") else "",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)

def summarize_sweep(path: Path) -> dict:
    recommended = None
    disputed = None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("Recommended:"):
            recommended = line.split(":", 1)[1].strip()
        elif line.startswith("Disputed reference items:"):
            disputed = int(line.split(":", 1)[1].strip())
    return {"path": str(path), "recommended": recommended, "disputed": disputed}
