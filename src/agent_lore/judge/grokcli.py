from __future__ import annotations

import json
import subprocess
import tempfile
import time
from typing import Callable

from agent_lore.judge.base import JudgeResult, Question
from agent_lore.judge.lmstudio import _map_answers, _prompt, _schema

Runner = Callable[[list[str], float], subprocess.CompletedProcess]


def _run(cmd: list[str], timeout_s: float) -> subprocess.CompletedProcess:
    # Neutral empty cwd and one turn: the Grok Build agent answers from the prompt, never touches files.
    with tempfile.TemporaryDirectory(prefix="agent-lore-grok-") as cwd:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout_s)


class GrokCLIJudge:
    """Judge via the Grok Build CLI (`grok -p ... --json-schema ...`), reading `structuredOutput`."""

    def __init__(self, name: str = "grok-cli", timeout_s: float = 300, runner: Runner | None = None, binary: str = "grok"):
        self.name = name
        self.timeout_s = timeout_s
        self._runner = runner or _run
        self._binary = binary

    def ask(self, window: str, questions: list[Question]) -> JudgeResult:
        started = time.perf_counter()
        cmd = [self._binary, "-p", _prompt(window, questions), "--json-schema", json.dumps(_schema(questions)), "--max-turns", "1"]
        try:
            proc = self._runner(cmd, self.timeout_s)
        except (OSError, subprocess.TimeoutExpired) as e:
            return self._fail(started, f"{type(e).__name__}: {e}")
        if proc.returncode != 0:
            return self._fail(started, f"exit {proc.returncode}: {(proc.stderr or proc.stdout)[:300]}")
        try:
            data = json.loads(proc.stdout)
            structured = data.get("structuredOutput")
            if not isinstance(structured, dict):
                structured = json.loads(data.get("text") or "")
            answers = _map_answers(structured, questions)
        except (json.JSONDecodeError, KeyError, TypeError, ValueError, AttributeError) as e:
            return self._fail(started, f"invalid json: {e}")
        usage = data.get("usage") or {}
        tokens = usage.get("input_tokens")
        model = next(iter(data.get("modelUsage") or {}), self.name)
        return JudgeResult(answers, True, None, time.perf_counter() - started, model, None if tokens is None else int(tokens))

    def _fail(self, started: float, error: str) -> JudgeResult:
        return JudgeResult({}, False, error, time.perf_counter() - started, self.name)
