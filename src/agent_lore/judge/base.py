from __future__ import annotations
from dataclasses import dataclass
from typing import Protocol

@dataclass(frozen=True)
class Question:
    key: str
    kind: str  # noul|choice|score|text
    instructions: str
    options: tuple[str, ...] = ()

@dataclass
class JudgeResult:
    answers: dict[str, object]
    ok: bool
    error: str | None
    latency_s: float
    model: str
    prompt_tokens: int | None = None

class Judge(Protocol):
    name: str
    def ask(self, window: str, questions: list[Question]) -> JudgeResult: ...
