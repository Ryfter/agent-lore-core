"""Model usage on this machine, from LM Studio's and Ollama's server logs, Strata's engine log and Unsloth Studio's
saved chats: which models were called, how often, how long it took and how many tokens. Counts only. Prompts and
replies are in some of those places and are never read into anything kept here.

With `lmstudio_log_days` set, logs older than that are deleted after they are counted.

The totals go to `reports/<tool>-usage-<machine>.csv`, and a day already there is kept after the logs for it are gone.
Only LM Studio's logs are ever deleted. With LM Link, the machine that asked and the machine that ran a model may both log the same call, so do
not add machines together.
"""
from __future__ import annotations

import csv
import json
import os
import re
import sqlite3
import sys
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

from agent_lore.config import Config

_HEAD = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\]\s*\[(\w+)\](.*)")
_MODEL = re.compile(r"\[([^\]]+)\] (.*)")
_USAGE = re.compile(r'\s*"(prompt_tokens|completion_tokens)": (\d+)')
_EMBED_MODEL = re.compile(r'\s*"model": "([^"]+)"')
_FIELDS = ("day", "model", "kind", "requests", "timed", "seconds", "with_tokens", "prompt_tokens", "completion_tokens")
_NUMBERS = _FIELDS[3:]
_LOG_NAME = re.compile(r"(\d{4}-\d\d-\d\d)\.\d+\.log")  # LM Studio's own naming; nothing else is deleted
_GIVE_UP = timedelta(hours=1)  # a call with no end by then failed or was cancelled


def scan(log_dir: Path) -> list[dict]:
    """One row per day, model and kind (chat or embedding). `timed` and `with_tokens` say how many of the requests
    the seconds and token totals cover: LM Studio logs no token counts for most streamed replies."""
    rows: dict[tuple[str, str, str], dict] = {}
    waiting: dict[str, list[tuple[datetime, str]]] = defaultdict(list)  # model -> calls not yet finished

    def row(day: str, model: str, kind: str) -> dict:
        key = (day, model, kind)
        if key not in rows:
            rows[key] = {"day": day, "model": model, "kind": kind, **dict.fromkeys(_NUMBERS, 0)}
        return rows[key]

    def order(path: Path):  # 2026-12-26.10.log comes after 2026-12-26.2.log
        day, _, part = path.stem.partition(".")
        return day, int(part) if part.isdigit() else 0

    for path in sorted(log_dir.rglob("*.log"), key=order):
        usage: dict | None = None  # the row taking token counts from the reply being printed
        seen: set[str] = set()
        embedding = None  # the day of an embeddings request whose model is on a following line
        with path.open(encoding="utf-8", errors="replace") as fh:
            for line in fh:
                head = _HEAD.match(line)
                if head is None:
                    if usage is not None and (m := _USAGE.match(line)) and m[1] not in seen:
                        if not seen:
                            usage["with_tokens"] += 1
                        seen.add(m[1])
                        usage[m[1]] += int(m[2])
                    elif embedding is not None and (m := _EMBED_MODEL.match(line)):
                        row(embedding, m[1], "embedding")["requests"] += 1
                        embedding = None
                    continue
                usage, embedding = None, None
                stamp, _, rest = head.groups()
                if "POST to /v1/embeddings" in rest:
                    embedding = stamp[:10]
                    continue
                if "Server stopped" in rest or "HTTP server listening" in rest:
                    waiting.clear()
                    continue
                m = _MODEL.match(rest.strip())
                if m is None:
                    continue
                model, message = m.groups()
                if message.startswith("Running chat completion"):
                    row(stamp[:10], model, "chat")["requests"] += 1
                    waiting[model].append((datetime.fromisoformat(stamp), stamp[:10]))
                    continue
                prediction = message.startswith("Generated prediction")
                if not prediction and not message.startswith("Finished streaming response"):
                    continue
                end = datetime.fromisoformat(stamp)
                queue = waiting[model]
                while queue and end - queue[0][0] > _GIVE_UP:
                    queue.pop(0)
                if not queue:
                    continue
                # Calls can overlap. Pairing first with first still gives the right total time.
                start, day = queue.pop(0)
                target = row(day, model, "chat")
                target["timed"] += 1
                target["seconds"] += int((end - start).total_seconds())
                if prediction:
                    usage, seen = target, set()
    return [rows[key] for key in sorted(rows)]


def prune(log_dir: Path, days: int, today: date | None = None) -> int:
    """Delete LM Studio's logs dated more than `days` days ago. The date is the one in the file name."""
    if days <= 0:
        return 0
    cutoff = ((today or date.today()) - timedelta(days=days)).isoformat()
    removed = 0
    for path in log_dir.rglob("*.log"):
        m = _LOG_NAME.fullmatch(path.name)
        if m is None or m[1] >= cutoff or path.is_symlink():
            continue
        try:
            path.unlink()
            removed += 1
        except OSError:
            pass  # held open: the next run tries again
    return removed

def _adder():
    rows: dict[tuple[str, str, str], dict] = {}

    def row(day: str, model: str, kind: str) -> dict:
        return rows.setdefault((day, model, kind),
                               {"day": day, "model": model, "kind": kind, **dict.fromkeys(_NUMBERS, 0)})
    return rows, row


_GIN = re.compile(r'\[GIN\] (\d{4})/(\d\d)/(\d\d) - [\d:]+ \| 200 \|\s*([^|]+?)\s*\|[^|]*\| POST\s+"(/[^"?]+)')
_OLLAMA_CHAT = ("/api/chat", "/api/generate", "/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses")
_OLLAMA_EMBED = ("/api/embed", "/api/embeddings", "/v1/embeddings")
_PING = 0.05  # seconds: /api/generate with no prompt only loads or unloads a model
_LOADING = re.compile(r'msg="using llama-server for model" model="?(.+?)[\\/]blobs[\\/]sha256-([0-9a-f]+)')
_UNITS = {"h": 3600, "m": 60, "s": 1, "ms": 0.001, "µs": 0.000001}


def _seconds(text: str) -> float:
    """A Go duration: 1h15m30s, 3.29s, 122.91ms."""
    return sum(float(n) * _UNITS[u] for n, u in re.findall(r"([\d.]+)(ms|µs|h|m|s)", text))


def _blob_name(folders: set[Path], digest: str) -> str:
    """`name:tag` of the manifest that holds this weights blob. The model folder may have moved since a log line was
    written, so every folder the logs name is searched."""
    for models in sorted(folders):
        for manifest in sorted(models.glob("manifests/*/*/*/*")):
            try:
                layers = json.loads(manifest.read_text(encoding="utf-8"))["layers"]
                if any(layer["digest"].removeprefix("sha256:") == digest for layer in layers):
                    return f"{manifest.parent.name}:{manifest.name}"
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue
    return f"sha256-{digest[:12]}"


def scan_ollama(log_dir: Path) -> list[dict]:
    """Ollama's request lines name no model, so a call is put down to the model loaded last before it."""
    rows, row = _adder()
    folders: set[Path] = set()
    model = "unknown"  # a blob digest until the end, when every model folder is known

    def first_line(path: Path) -> str:
        with path.open(encoding="utf-8", errors="replace") as fh:
            return next(fh, "")

    for path in sorted(log_dir.glob("server*.log"), key=first_line):  # each file starts with its time
        prompt, done = 0, []  # tokens of the replies printed since the last request line
        with path.open(encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if m := _LOADING.search(line):
                    folders.add(Path(m[1]))
                    model = m[2]
                elif m := re.search(r"task\.n_tokens = (\d+)", line):
                    prompt = int(m[1])
                elif m := re.search(r"(?<!prompt )eval time =\s*[\d.]+ ms /\s*(\d+) tokens", line):
                    done.append((prompt, int(m[1])))
                    prompt = 0
                elif m := _GIN.match(line):
                    path_, seconds = m[5], _seconds(m[4])
                    kind = "chat" if path_ in _OLLAMA_CHAT else "embedding" if path_ in _OLLAMA_EMBED else None
                    if kind is None or (path_ == "/api/generate" and seconds < _PING):
                        continue
                    target = row(f"{m[1]}-{m[2]}-{m[3]}", model, kind)
                    target["requests"] += 1
                    target["timed"] += 1
                    target["seconds"] += seconds
                    if kind == "chat" and done:  # overlapping calls can swap replies; the totals stay right
                        used = done.pop(0)
                        target["with_tokens"] += 1
                        target["prompt_tokens"] += used[0]
                        target["completion_tokens"] += used[1]
    named, add = _adder()
    names = {digest: _blob_name(folders, digest) for _, digest, _ in rows if digest != "unknown"}
    for (day, digest, kind), r in rows.items():
        target = add(day, names.get(digest, digest), kind)
        for field in _NUMBERS:
            target[field] += r[field]
    for r in named.values():
        r["seconds"] = round(r["seconds"])
    return [named[key] for key in sorted(named)]


def scan_strata(log_dir: Path) -> list[dict]:
    """Strata's reply lines carry no time: a file's calls go to the day it was last written. It prints no prompt size
    for short prompts, so only reply tokens are counted."""
    rows, row = _adder()
    for path in sorted(log_dir.rglob("*.log")):
        model = "unknown"
        day = date.fromtimestamp(path.stat().st_mtime).isoformat()
        with path.open(encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if m := re.search(r"\[strata\] ([A-Za-z][\w.-]*\d[\w.-]*): ", line):
                    model = m[1]
                elif m := re.search(r"\[strata\] done: (\d+) tokens in (\d+) s", line):
                    target = row(day, model, "chat")
                    target["requests"] += 1
                    target["timed"] += 1
                    target["with_tokens"] += 1
                    target["completion_tokens"] += int(m[1])
                    target["seconds"] += int(m[2])
    return [rows[key] for key in sorted(rows)]


def _find(value, names: tuple[str, ...]):
    """The first of `names` anywhere inside nested JSON."""
    if isinstance(value, dict):
        for name in names:
            if value.get(name) not in (None, ""):
                return value[name]
        value = list(value.values())
    if isinstance(value, list):
        for item in value:
            if (found := _find(item, names)) is not None:
                return found
    return None


def scan_unsloth(db: Path) -> list[dict]:
    """Unsloth Studio logs no model calls; its saved replies carry model, tokens and time. Only those are read."""
    rows, row = _adder()
    con = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)
    try:
        replies = con.execute("SELECT created_at, metadata_json FROM chat_messages WHERE role = 'assistant'").fetchall()
    finally:
        con.close()
    for created, raw in replies:
        try:
            meta = json.loads(raw or "{}")
            if isinstance(created, (int, float)):
                day = date.fromtimestamp(created / 1000 if created > 1e11 else created).isoformat()
            else:
                day = date.fromisoformat(str(created)[:10]).isoformat()
            target = row(day, str(_find(meta, ("responseModelId", "modelId")) or "unknown"), "chat")
            target["requests"] += 1
            if (ms := _find(meta, ("durationMs",))) is not None:
                target["timed"] += 1
                target["seconds"] += float(ms) / 1000
            prompt, reply = _find(meta, ("promptTokens", "prompt_n")), _find(meta, ("completionTokens", "predicted_n"))
            if reply is not None:
                target["with_tokens"] += 1
                target["prompt_tokens"] += int(prompt or 0)
                target["completion_tokens"] += int(reply)
        except (ValueError, TypeError, OverflowError, OSError):
            continue
    for r in rows.values():
        r["seconds"] = round(r["seconds"])
    return [rows[key] for key in sorted(rows)]


def lmstudio_logs(home: Path | None = None) -> Path:
    """LM Studio's server logs. Its folder can live elsewhere, and then a pointer file in the home folder says where."""
    home = home or Path.home()
    pointer = home / ".lmstudio-home-pointer"
    moved = pointer.read_text(encoding="utf-8-sig", errors="replace").strip() if pointer.is_file() else ""
    return (Path(moved) if moved else home / ".lmstudio") / "server-logs"


def _save(cfg: Config, tool: str, found: list[dict]) -> dict:
    """Merge `found` into this machine's CSV for `tool` and total it by model."""
    out = cfg.data_dir / "reports" / f"{tool}-usage-{cfg.machine}.csv"
    kept: dict[tuple[str, str, str], dict] = {}
    if out.is_file():
        with out.open(newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                kept[(r["day"], r["model"], r["kind"])] = {**r, **{n: int(r[n]) for n in _NUMBERS}}
    for r in found:
        key = (r["day"], r["model"], r["kind"])
        if key not in kept or r["requests"] >= kept[key]["requests"]:  # fewer means part of that day's log is gone
            kept[key] = r
    if not kept:
        return {"path": None, "rows": 0, "models": {}}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, _FIELDS)
        writer.writeheader()
        writer.writerows(kept[key] for key in sorted(kept))
    os.replace(tmp, out)
    models: dict[str, dict] = {}
    for r in kept.values():
        total = models.setdefault(r["model"], dict.fromkeys(_NUMBERS, 0))
        for name in _NUMBERS:
            total[name] += r[name]
    summary = {
        model: {"requests": t["requests"],
                "avg_seconds": round(t["seconds"] / t["timed"], 1) if t["timed"] else None,
                "tokens": t["prompt_tokens"] + t["completion_tokens"], "requests_with_tokens": t["with_tokens"]}
        for model, t in sorted(models.items(), key=lambda item: -item[1]["requests"])
    }
    return {"path": str(out), "rows": len(kept), "models": summary}

def collect_usage(cfg: Config, log_dir: Path | None = None) -> dict:
    """LM Studio: count, save, and only then delete logs older than `lmstudio_log_days`."""
    logs = log_dir.expanduser() if log_dir else lmstudio_logs()
    result = _save(cfg, "lmstudio", scan(logs))
    return {**result, "logs_removed": prune(logs, cfg.lmstudio_log_days)}


def collect_others(cfg: Config, home: Path | None = None) -> dict:
    """The other tools found on this machine. One that fails reports its error and leaves the rest alone."""
    home = home or Path.home()
    ollama = home / ("AppData/Local/Ollama" if sys.platform == "win32" else ".ollama/logs")
    strata = home / "AppData/Local/Strata"
    unsloth = home / ".unsloth/studio/studio.db"
    results = {}
    for tool, place, scanner in (("ollama", ollama, scan_ollama), ("strata", strata, scan_strata),
                                 ("unsloth", unsloth, scan_unsloth)):
        if not place.exists():
            continue
        try:
            results[tool] = _save(cfg, tool, scanner(place))
        except (OSError, sqlite3.Error, ValueError) as exc:
            results[tool] = {"error": f"{type(exc).__name__}: {exc}"}
    return results
