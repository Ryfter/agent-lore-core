from __future__ import annotations
from agent_lore.judge.base import Question

CATEGORIES = ("path-guess", "wrong-assumption", "ignored-instruction", "tool-misuse", "env-permission",
              "verbose-output", "loop", "scope-creep", "not-a-problem", "other")

# Short human descriptions. Jev choice criteria is option -> description.
CATEGORY_CRITERIA = {
    "path-guess": "guessed a wrong file path",
    "wrong-assumption": "acted on a wrong assumption about the code or the task",
    "ignored-instruction": "ignored an instruction the user already gave",
    "tool-misuse": "called a tool incorrectly or when another tool was needed",
    "env-permission": "blocked by the environment, a permission, or a missing tool",
    "verbose-output": "wrote far more output than the task needed",
    "loop": "repeated the same action without making progress",
    "scope-creep": "changed or explored more than the task asked for",
    "not-a-problem": "the flagged spot is expected or harmless, not a real mistake",
    "other": "a real problem that does not fit the other categories",
}

STANDARD_QUESTIONS = [
    Question("real_problem", "noul", "Did the coding agent make a mistake or waste effort in the flagged (>>>) part of this excerpt? An expected, harmless error (e.g. a test failing as part of TDD) is not a problem."),
    Question("category", "choice", "Which best describes the agent's problem?", CATEGORIES),
    Question("cost", "score", "How much time or tokens did this problem waste?", ("trivial", "minor", "moderate", "major", "severe")),
    Question("root_cause", "text", "In one sentence, what caused the problem? If none, say 'none'."),
]
