"""Mixed mode: Jev judges every flag; the Grok CLI re-judges the ones Jev isn't sure are harmless.

Jev is cheap and ranks well, so it decides the clear "no" cases. Grok is
the best judge on the gold set but slower and metered, so it sees only windows Jev scores at least
`escalate_at`, a cutoff picked on a labelled sample. The answer carries
`confirmed`, which the pipeline stores as is.
"""
from __future__ import annotations

import time

from agent_lore.judge.base import Judge, JudgeResult, Question


class MixedJudge:
    def __init__(self, first: Judge, second: Judge, escalate_at: float, confirm_at: float):
        self.first = first
        self.second = second
        self.escalate_at = escalate_at
        self.confirm_at = confirm_at
        self.name = f"{first.name}>{second.name}"
        self.stage = ""  # which judges answered the last window: "jev" or "jev+grok"

    def ask(self, window: str, questions: list[Question]) -> JudgeResult:
        started = time.perf_counter()
        first = self.first.ask(window, questions)
        if not first.ok:
            return first
        p = float(first.answers.get("real_problem") or 0.0)
        if p < self.escalate_at:
            self.stage = self.first.name
            return JudgeResult({**first.answers, "confirmed": False}, True, None,
                               time.perf_counter() - started, first.model, first.prompt_tokens)
        second = self.second.ask(window, questions)
        if not second.ok:
            return JudgeResult({}, False, f"{self.second.name}: {second.error}", time.perf_counter() - started, second.model)
        self.stage = f"{self.first.name}+{self.second.name}"
        confirmed = float(second.answers.get("real_problem") or 0.0) >= self.confirm_at
        return JudgeResult({**second.answers, "confirmed": confirmed}, True, None,
                           time.perf_counter() - started, second.model, second.prompt_tokens)
