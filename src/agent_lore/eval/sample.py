from __future__ import annotations

import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import httpx

from agent_lore.config import Config
from agent_lore.detect import build_window
from agent_lore.db import connect
from agent_lore.judge.base import JudgeResult
from agent_lore.judge.lmstudio import LMStudioJudge
from agent_lore.judge.questions import STANDARD_QUESTIONS

OPENROUTER_URL = "https://openrouter.ai/api/v1"
# OpenRouter carries only GLM-5.3 Flash; the second reference is the Grok Build CLI (not a model via OpenRouter).
REFERENCE_MODELS = ("z-ai/glm-5.3-flash",)
PARALLEL_WORKERS = 4

def select_flags(flags: list[dict], n: int, seed: int = 7, max_per_session: int = 3,
                 window_of=None) -> list[dict]:
    """Even round-robin across rules. Remainder goes to the earliest rules. At most max_per_session."""
    pools: dict[str, list[dict]] = {}
    for flag in flags:
        if "window" in flag and not str(flag.get("window") or "").strip():
            continue
        pools.setdefault(str(flag["rule"]), []).append(flag)
    rng = random.Random(seed)
    for pool in pools.values():
        rng.shuffle(pool)
    rules = sorted(pools)
    index = {rule: 0 for rule in rules}
    selected: list[dict] = []
    per_session: dict[str, int] = {}

    def next_eligible(rule: str) -> dict | None:
        pool = pools[rule]
        while index[rule] < len(pool):
            flag = pool[index[rule]]
            index[rule] += 1
            if per_session.get(flag["sid"], 0) >= max_per_session:
                continue
            if "window" not in flag and window_of is not None:
                text = window_of(flag)
                if not str(text or "").strip():
                    continue
                flag = {**flag, "window": text}
            elif "window" in flag and not str(flag.get("window") or "").strip():
                continue
            return flag
        return None

    progress = True
    while len(selected) < n and progress:
        progress = False
        for rule in rules:
            if len(selected) >= n:
                break
            flag = next_eligible(rule)
            if flag is None:
                continue
            selected.append(flag)
            per_session[flag["sid"]] = per_session.get(flag["sid"], 0) + 1
            progress = True
    return selected

def sample_windows(cfg: Config, n: int = 120, out: Path | None = None, seed: int = 7,
                   exclude_sids: frozenset[str] = frozenset(), max_per_session: int = 3) -> Path:
    """Flag windows, even across rules, plus n // 6 unflagged control windows. Sessions in exclude_sids are
    skipped entirely (distillation keeps the gold set's sessions out of its training data)."""
    con = connect(cfg)
    try:
        raw_flags = [
            {"rule": rule, "sid": sid, "turn_from": int(turn_from), "turn_to": int(turn_to)}
            for rule, sid, turn_from, turn_to in con.execute(
                "SELECT rule, sid, turn_from, turn_to FROM flags ORDER BY rule, sid, turn_from, turn_to"
            ).fetchall()
            if sid not in exclude_sids
        ]
        built: dict[tuple, str] = {}

        def window_of(flag: dict) -> str:
            key = (flag["sid"], int(flag["turn_from"]), int(flag["turn_to"]))
            if key not in built:
                built[key] = build_window(con, flag["sid"], int(flag["turn_from"]), int(flag["turn_to"]))
            return built[key]

        chosen = select_flags(raw_flags, n, seed, max_per_session=max_per_session, window_of=window_of)
        spans: dict[str, list[tuple[int, int]]] = {}
        for flag in raw_flags:
            spans.setdefault(flag["sid"], []).append((flag["turn_from"], flag["turn_to"]))
        eligible = []
        for sid, seq in con.execute(
            "SELECT sid, seq FROM turns WHERE role = 'assistant' ORDER BY sid, seq"
        ).fetchall():
            seq = int(seq)
            if sid in exclude_sids or any(a <= seq <= b for a, b in spans.get(sid, ())):
                continue
            eligible.append((sid, seq))
        rng = random.Random(seed)
        rng.shuffle(eligible)
        controls = []
        for sid, seq in eligible:
            if len(controls) >= n // 6:
                break
            text = build_window(con, sid, seq, seq)
            if not text.strip():
                continue
            controls.append({"rule": "control", "sid": sid, "turn_from": seq, "turn_to": seq, "window": text})
    finally:
        con.close()

    rows = []
    seen: set[str] = set()
    for item in [*chosen, *controls]:
        wid = f"{item['rule']}|{item['sid']}|{item['turn_from']}|{item['turn_to']}"
        if wid in seen:
            continue
        seen.add(wid)
        rows.append({
            "id": wid,
            "rule": item["rule"],
            "sid": item["sid"],
            "turn_from": int(item["turn_from"]),
            "turn_to": int(item["turn_to"]),
            "window": item["window"],
        })
    if out is None:
        day = datetime.now(timezone.utc).strftime("%Y%m%d")
        out = cfg.data_dir / "eval" / f"evalset-{day}.jsonl"
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return out

def consensus_of(answers: list[dict | None]) -> dict:
    """Noul is the mean. Category and cost are kept only when every judge agrees."""
    if not answers or any(item is None or "real_problem" not in item for item in answers):
        return {"real_problem": None, "category": None, "cost": None, "disputed": True}
    present = [item for item in answers if item is not None]
    real = sum(float(item["real_problem"]) for item in present) / len(present)
    categories = [item.get("category") for item in present]
    costs = [item.get("cost") for item in present]
    category_ok = all(value == categories[0] for value in categories)
    cost_ok = all(value == costs[0] for value in costs)
    return {
        "real_problem": real,
        "category": categories[0] if category_ok else None,
        "cost": costs[0] if cost_ok else None,
        "disputed": not (category_ok and cost_ok),
    }

def default_reference_judges(http: httpx.Client | None = None) -> list[LMStudioJudge]:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")
    # Reasoning models spend the default 600-token budget before the JSON object.
    # Low effort keeps a short trace so the answer still fits.
    extra = {"max_tokens": 2000, "reasoning": {"effort": "low"}}
    from agent_lore.judge.grokcli import GrokCLIJudge
    return [LMStudioJudge(OPENROUTER_URL, model, api_key=key, http=http, extra_body=extra) for model in REFERENCE_MODELS] + [GrokCLIJudge()]

def cache_path(evalset: Path) -> Path:
    return Path(evalset).parent / "judge-cache.jsonl"

def load_cache(path: Path) -> dict[tuple[str, str], dict]:
    found: dict[tuple[str, str], dict] = {}
    if not path.exists():
        return found
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = (row["judge"], row["window_id"])
        prev = found.get(key)
        if prev is None or row.get("ok") or not prev.get("ok"):
            found[key] = row
    return found

_append_lock = threading.Lock()

def append_cache(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(row, ensure_ascii=False) + "\n"
    with _append_lock:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line)

def read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows

def run_cached(judge, rows: list[dict], cache_file: Path, workers: int, judge_key: str | None = None) -> list[dict]:
    key_name = judge_key or judge.name
    cache = load_cache(cache_file)
    results: dict[str, dict] = {}
    todo = []
    for row in rows:
        hit = cache.get((key_name, row["id"]))
        if hit and hit.get("ok"):
            results[row["id"]] = hit
        else:
            todo.append(row)

    def work(row: dict) -> dict:
        started = time.perf_counter()
        try:
            result = judge.ask(row["window"], STANDARD_QUESTIONS)
        except Exception as exc:
            result = JudgeResult({}, False, f"{type(exc).__name__}: {exc}", time.perf_counter() - started, key_name)
        record = {
            "judge": key_name,
            "window_id": row["id"],
            "ok": bool(result.ok),
            "answers": result.answers if result.ok else {},
            "error": result.error,
            "latency_s": result.latency_s,
            "model": result.model,
            "prompt_tokens": result.prompt_tokens,
        }
        append_cache(cache_file, record)
        return record

    if todo and workers <= 1:
        for index, row in enumerate(todo, start=1):
            results[row["id"]] = work(row)
            if index == len(todo) or index % 10 == 0:
                print(f"{key_name} {index}/{len(todo)}", file=sys.stderr)
    elif todo:
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(work, row): row["id"] for row in todo}
            for future in as_completed(futures):
                results[futures[future]] = future.result()
                done += 1
                if done == len(todo) or done % 10 == 0:
                    print(f"{key_name} {done}/{len(todo)}", file=sys.stderr)
    return [results[row["id"]] for row in rows]

def label_reference(cfg: Config, evalset: Path, judges=None) -> Path:
    del cfg
    owns_http = False
    http = None
    if judges is None:
        http = httpx.Client(timeout=180, limits=httpx.Limits(max_connections=8))
        owns_http = True
        judges = default_reference_judges(http)
    try:
        rows = read_jsonl(evalset)
        store = cache_path(evalset)
        by_judge = {
            judge.name: run_cached(judge, rows, store, PARALLEL_WORKERS) for judge in judges
        }
        written = []
        for index, row in enumerate(rows):
            packed = {}
            answers: list[dict | None] = []
            for judge in judges:
                record = by_judge[judge.name][index]
                packed[judge.name] = {
                    "ok": record["ok"],
                    "answers": record["answers"],
                    "error": record["error"],
                    "latency_s": record["latency_s"],
                }
                answers.append(record["answers"] if record["ok"] else None)
            written.append({"id": row["id"], "judges": packed, "consensus": consensus_of(answers)})
        out = Path(evalset).with_name("labels-reference.jsonl")
        out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in written), encoding="utf-8")
        return out
    finally:
        if owns_http and http is not None:
            http.close()

def summarize_evalset(path: Path) -> dict:
    by_rule: dict[str, int] = {}
    for row in read_jsonl(path):
        rule = str(row.get("rule") or "")
        by_rule[rule] = by_rule.get(rule, 0) + 1
    return {"path": str(path), "rows": sum(by_rule.values()), "by_rule": by_rule}

def summarize_labels(path: Path) -> dict:
    ok = failed = disputed = 0
    for row in read_jsonl(path):
        judges = row.get("judges") or {}
        if judges and all(bool(item.get("ok")) for item in judges.values()):
            ok += 1
        else:
            failed += 1
        if (row.get("consensus") or {}).get("disputed"):
            disputed += 1
    return {"path": str(path), "rows": ok + failed, "ok": ok, "failed": failed, "disputed": disputed}
