from __future__ import annotations
import time
import httpx
from agent_lore.judge.base import JudgeResult, Question
from agent_lore.judge.questions import CATEGORY_CRITERIA

_URL = "https://api.typesafe.ai/v1/systemone"

class JevJudge:
    """TypeSafe System One adapter. Text questions are skipped (Jev does not generate)."""

    def __init__(self, api_key: str, model: str = "jev-latest", http: httpx.Client | None = None,
                 timeout_s: float = 180):
        self.api_key = api_key
        self.model = model
        self.name = model
        self.http = http
        self.timeout_s = timeout_s

    def ask(self, window: str, questions: list[Question]) -> JudgeResult:
        started = time.perf_counter()
        body = {"state": {"excerpt": window}, "model": self.model, "questions": _questions(questions)}
        headers = {"Authorization": f"Bearer {self.api_key}"}
        try:
            resp = _post(self.http, self.timeout_s, _URL, body, headers)
        except Exception as e:
            return _fail(self.model, started, f"{type(e).__name__}: {e}")
        if resp.status_code >= 400:
            return _fail(self.model, started, f"http {resp.status_code}")
        try:
            data = resp.json()
            answers = _map_answers(data["answers"])
        except Exception as e:
            return _fail(self.model, started, f"invalid json: {e}")
        usage = data.get("usage") or {}
        tokens = usage.get("input_tokens")
        return JudgeResult(answers, True, None, time.perf_counter() - started,
                           data.get("model") or self.model, None if tokens is None else int(tokens))

def _questions(questions: list[Question]) -> dict:
    out = {}
    for q in questions:
        if q.kind == "text":
            continue
        if q.kind == "noul":
            out[q.key] = {"type": "noul", "instructions": q.instructions}
        elif q.kind == "choice":
            out[q.key] = {"type": "choice", "instructions": q.instructions,
                          "criteria": {opt: CATEGORY_CRITERIA.get(opt, opt) for opt in q.options}}
        elif q.kind == "score":
            out[q.key] = {"type": "score", "instructions": q.instructions, "criteria": list(q.options)}
    return out

def _map_answers(raw: dict) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, ans in raw.items():
        kind = ans["type"]
        probs = ans.get("probabilities")
        if kind == "noul":
            out[key] = float(ans["noul"])
        elif kind == "choice":
            out[key] = ans["choice"]
        elif kind == "score":
            if not isinstance(probs, dict) or not probs:
                raise ValueError(f"score {key} missing probabilities")
            # Legend keys are 0-based. Contract level is that index plus one.
            best = max(probs, key=lambda k: (float(probs[k]), -int(k)))
            out[key] = int(best) + 1
        else:
            raise ValueError(f"unsupported answer type {kind}")
        if isinstance(probs, dict):
            out[f"{key}__probs"] = dict(probs)
    return out

def _post(http: httpx.Client | None, timeout_s: float, url: str, body: dict, headers: dict) -> httpx.Response:
    owns = http is None
    client = http or httpx.Client(timeout=timeout_s)
    try:
        return client.post(url, json=body, headers=headers)
    finally:
        if owns:
            client.close()

def _fail(model: str, started: float, error: str) -> JudgeResult:
    return JudgeResult({}, False, error, time.perf_counter() - started, model)
