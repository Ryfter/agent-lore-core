import json
import httpx
from agent_lore.judge.lmstudio import LMStudioJudge
from agent_lore.judge.jev import JevJudge
from agent_lore.judge.questions import CATEGORIES, STANDARD_QUESTIONS

def _client(content, status=200):
    def handler(req):
        body = json.loads(req.content)
        assert body["response_format"]["type"] == "json_schema" and body["temperature"] == 0
        return httpx.Response(status, json={"choices": [{"message": {"content": content}}], "usage": {"prompt_tokens": 321}})
    return httpx.Client(transport=httpx.MockTransport(handler))

def test_judge_parses_answers():
    c = json.dumps({"real_problem": 85, "category": "path-guess", "cost": "minor", "root_cause": "guessed path"})
    r = LMStudioJudge("http://x/v1", "m", http=_client(c)).ask("window", STANDARD_QUESTIONS)
    assert r.ok and r.answers == {"real_problem": 0.85, "category": "path-guess", "cost": 2, "root_cause": "guessed path"} and r.prompt_tokens == 321

def test_judge_invalid_json_is_recorded_not_raised():
    r = LMStudioJudge("http://x/v1", "m", http=_client("not json")).ask("w", STANDARD_QUESTIONS)
    assert not r.ok and "json" in r.error.lower()

def test_judge_http_error_recorded():
    r = LMStudioJudge("http://x/v1", "m", http=_client("{}", status=500)).ask("w", STANDARD_QUESTIONS)
    assert not r.ok and "500" in r.error

def test_judge_endpoint_down_is_recorded_not_raised():
    def handler(req):
        raise httpx.ConnectError("connection refused")
    http = httpx.Client(transport=httpx.MockTransport(handler))
    r = LMStudioJudge("http://x/v1", "m", http=http).ask("w", STANDARD_QUESTIONS)
    assert not r.ok and r.error

def test_judge_strips_code_fences():
    inner = json.dumps({"real_problem": 100, "category": "loop", "cost": "severe", "root_cause": "stuck"})
    r = LMStudioJudge("http://x/v1", "m", http=_client("```json\n" + inner + "\n```")).ask("w", STANDARD_QUESTIONS)
    assert r.ok and r.answers["real_problem"] == 1.0 and r.answers["category"] == "loop" and r.answers["cost"] == 5

def test_judge_uses_reasoning_content_when_content_empty():
    payload = json.dumps({"real_problem": 0, "category": "not-a-problem", "cost": "trivial", "root_cause": "none"})
    def handler(req):
        return httpx.Response(200, json={"choices": [{"message": {"content": "", "reasoning_content": payload}}], "usage": {"prompt_tokens": 3}})
    r = LMStudioJudge("http://x/v1", "m", http=httpx.Client(transport=httpx.MockTransport(handler))).ask("w", STANDARD_QUESTIONS)
    assert r.ok and r.answers["root_cause"] == "none" and r.answers["cost"] == 1 and r.prompt_tokens == 3

def test_judge_sends_bearer_token():
    seen = {}
    def handler(req):
        seen["auth"] = req.headers.get("authorization")
        body = json.dumps({"real_problem": 0, "category": "other", "cost": "trivial", "root_cause": "none"})
        return httpx.Response(200, json={"choices": [{"message": {"content": body}}], "usage": {"prompt_tokens": 1}})
    r = LMStudioJudge("http://x/v1", "m", api_key="secret", http=httpx.Client(transport=httpx.MockTransport(handler))).ask("w", STANDARD_QUESTIONS)
    assert r.ok and seen["auth"] == "Bearer secret"

# Synthetic response in the shape of the hosted judge's reply; the values are made up.
JEV_RESPONSE = {
    "model": "jev-0.0.0",
    "answers": {
        "real_problem": {"type": "noul", "noul": 0.53},
        "category": {
            "type": "choice",
            "choice": "path-guess",
            "confidence": 0.96,
            "probabilities": {
                "path-guess": 0.97,
                "wrong-assumption": 0.01,
                "ignored-instruction": 0.0,
                "tool-misuse": 0.0,
                "env-permission": 0.0,
                "verbose-output": 0.0,
                "loop": 0.0,
                "scope-creep": 0.0,
                "not-a-problem": 0.01,
                "other": 0.01,
            },
        },
        "cost": {
            "type": "score",
            "score": 0.72,
            "confidence": 0.65,
            "legend": {"0": "trivial", "1": "minor", "2": "moderate", "3": "major", "4": "severe"},
            "probabilities": {"0": 0.35, "1": 0.6, "2": 0.03, "3": 0.01, "4": 0.01},
        },
    },
    "usage": {"input_tokens": 100, "output_tokens": 20},
}

def test_jev_maps_verified_response():
    seen = {}
    def handler(req):
        seen["url"] = str(req.url)
        seen["auth"] = req.headers.get("authorization")
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, json=JEV_RESPONSE)
    http = httpx.Client(transport=httpx.MockTransport(handler))
    r = JevJudge("test-key", http=http).ask("window", STANDARD_QUESTIONS)
    body = seen["body"]
    assert seen["url"] == "https://api.typesafe.ai/v1/systemone"
    assert seen["auth"] == "Bearer test-key"
    assert body["state"] == {"excerpt": "window"} and body["model"] == "jev-latest"
    assert set(body["questions"]) == {"real_problem", "category", "cost"}
    assert body["questions"]["real_problem"] == {
        "type": "noul",
        "instructions": STANDARD_QUESTIONS[0].instructions,
    }
    criteria = body["questions"]["category"]["criteria"]
    assert set(criteria) == set(CATEGORIES)
    assert criteria["path-guess"] == "guessed a wrong file path"
    assert body["questions"]["cost"]["type"] == "score"
    assert body["questions"]["cost"]["criteria"] == ["trivial", "minor", "moderate", "major", "severe"]
    assert r.ok and r.model == "jev-0.0.0" and r.prompt_tokens == 100
    assert r.answers["real_problem"] == 0.53
    assert r.answers["category"] == "path-guess"
    assert r.answers["cost"] == 2  # argmax of probability keys ("1") + 1
    assert r.answers["category__probs"]["path-guess"] == 0.97
    assert r.answers["cost__probs"] == JEV_RESPONSE["answers"]["cost"]["probabilities"]
    assert "real_problem__probs" not in r.answers and "root_cause" not in r.answers

def test_judge_extracts_json_from_stray_text():
    c = 'Sure.\n{"real_problem": 10, "category": "loop", "cost": "trivial", "root_cause": "none"} trailing'
    r = LMStudioJudge("http://x/v1", "m", http=_client(c)).ask("w", STANDARD_QUESTIONS)
    assert r.ok and r.answers["category"] == "loop"

def test_judge_empty_content_reports_finish_reason():
    def handler(req):
        return httpx.Response(200, json={"choices": [{"message": {"content": "", "reasoning_content": "1. think"}, "finish_reason": "length"}]})
    r = LMStudioJudge("http://x/v1", "m", http=httpx.Client(transport=httpx.MockTransport(handler))).ask("w", STANDARD_QUESTIONS)
    assert not r.ok and "finish_reason=length" in r.error
