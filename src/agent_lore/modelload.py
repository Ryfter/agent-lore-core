"""Load a local LM Studio model through the `lms` CLI.

Shared by the judge and the diary, so loading is not tied to judge_mode.
"""
from __future__ import annotations

import json
import subprocess

# A window is up to ~5k tokens, and a thinking model reasons for several thousand more before it answers.
CONTEXT_TOKENS = 24576


def lms(*args: str) -> str:
    proc = subprocess.run(["lms", *args], capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=900)
    if proc.returncode != 0:
        raise RuntimeError((proc.stderr or proc.stdout or f"lms exited {proc.returncode}").strip()[-300:])
    return proc.stdout


def is_loaded(model: str, lms=lms) -> bool:
    loaded = json.loads(lms("ps", "--json") or "[]")
    return any(item.get("identifier") == model for item in loaded)


def ensure_loaded(model: str, lms=lms) -> bool:
    """Load `model` unless `lms ps` already shows it. True if it was already loaded."""
    if is_loaded(model, lms):
        return True
    lms("load", model, "-c", str(CONTEXT_TOKENS), "--gpu", "max", "--parallel", "1", "-y", "--identifier", model)
    return False
