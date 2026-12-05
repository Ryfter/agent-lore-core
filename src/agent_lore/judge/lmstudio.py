from __future__ import annotations
import json
import time
import httpx
from agent_lore.judge.base import JudgeResult, Question

class LMStudioJudge:
    """OpenAI-compatible chat judge. Also used for OpenRouter."""

    def __init__(self, base_url: str, model: str, timeout_s: float = 180, http: httpx.Client | None = None,
                 api_key: str | None = None, extra_body: dict | None = None):
        self.base_url = base_url
        self.model = model
        self.name = model
        self.timeout_s = timeout_s
        self.http = http
        self.api_key = api_key
        self.extra_body = extra_body

    def ask(self, window: str, questions: list[Question]) -> JudgeResult:
        started = time.perf_counter()
        body = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 600,
            "messages": [{"role": "user", "content": _prompt(window, questions)}],
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "judgement", "strict": True, "schema": _schema(questions)}},
        }
        if self.extra_body:
            body.update(self.extra_body)
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        url = self.base_url.rstrip("/") + "/chat/completions"
        try:
            resp = _post(self.http, self.timeout_s, url, body, headers)
        except Exception as e:
            return _fail(self.model, started, f"{type(e).__name__}: {e}")
        if resp.status_code >= 400:
            return _fail(self.model, started, f"http {resp.status_code}: {(resp.text or '')[:120]}".rstrip(": "))
        try:
            data = resp.json()
        except json.JSONDecodeError as e:
            return _fail(self.model, started, f"invalid json: {e}")
        try:
            choice = data["choices"][0]
            message = choice["message"]
            try:
                parsed = _extract_json(_message_text(message))
            except json.JSONDecodeError as e:
                # Reasoning models that exhaust max_tokens return empty content; say so.
                raise json.JSONDecodeError(f"{e.msg} (finish_reason={choice.get('finish_reason')})", e.doc, e.pos) from e
            if not isinstance(parsed, dict):
                raise ValueError("expected an object")
            answers = _map_answers(parsed, questions)
        except json.JSONDecodeError as e:
            return _fail(data.get("model") or self.model, started, f"invalid json: {e}")
        except (KeyError, IndexError, TypeError, ValueError) as e:
            return _fail(data.get("model") or self.model, started, f"invalid json: {e}")
        usage = data.get("usage") or {}
        tokens = usage.get("prompt_tokens", usage.get("input_tokens"))
        return JudgeResult(answers, True, None, time.perf_counter() - started,
                           data.get("model") or self.model, None if tokens is None else int(tokens))

def _schema(questions: list[Question]) -> dict:
    props: dict = {}
    for q in questions:
        if q.kind == "noul":
            props[q.key] = {"type": "integer", "minimum": 0, "maximum": 100}
        elif q.kind in ("choice", "score"):
            props[q.key] = {"type": "string", "enum": list(q.options)}
        else:
            props[q.key] = {"type": "string"}
    return {"type": "object", "additionalProperties": False, "properties": props,
            "required": [q.key for q in questions]}

def _prompt(window: str, questions: list[Question]) -> str:
    lines = ["Answer every question about this excerpt. Return only the JSON object."]
    for q in questions:
        hint = ""
        if q.kind == "noul":
            hint = " Integer from 0 (no) to 100 (yes)."
        elif q.options:
            hint = " One of: " + ", ".join(q.options) + "."
        lines.append(f"{q.key}: {q.instructions}{hint}")
    lines.append("")
    lines.append(window)
    return "\n".join(lines)

def _map_answers(raw: dict, questions: list[Question]) -> dict[str, object]:
    out: dict[str, object] = {}
    for q in questions:
        if q.key not in raw:
            raise ValueError(f"missing answer for {q.key}")
        value = raw[q.key]
        if q.kind == "noul":
            out[q.key] = float(value) / 100.0
        elif q.kind == "choice":
            if q.options and value not in q.options:
                raise ValueError(f"choice {q.key} not in options")
            out[q.key] = value
        elif q.kind == "score":
            if value not in q.options:
                raise ValueError(f"score {q.key} not in levels")
            out[q.key] = q.options.index(value) + 1
        else:
            out[q.key] = value if isinstance(value, str) else str(value)
    return out

def _message_text(message: dict) -> str:
    text = _as_text(message.get("content")).strip()
    if text:
        return text
    for key in ("reasoning_content", "reasoning"):
        alt = _as_text(message.get(key)).strip()
        if alt:
            return alt
    return ""

def _as_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("content") or ""))
        return "\n".join(p for p in parts if p)
    if isinstance(value, dict):
        return json.dumps(value)
    return str(value)

def _strip_fences(text: str) -> str:
    t = text.strip()
    if not t.startswith("```"):
        return t
    lines = t.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()

def _extract_json(text: str):
    """Parse the reply, or else the first JSON object embedded in it (stray prefix/suffix text)."""
    t = _strip_fences(text)
    try:
        return json.loads(t)
    except json.JSONDecodeError as first:
        decoder = json.JSONDecoder()
        start = t.find("{")
        while start != -1:
            try:
                obj, _ = decoder.raw_decode(t, start)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass
            start = t.find("{", start + 1)
        raise first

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
