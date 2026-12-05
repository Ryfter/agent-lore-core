import json, subprocess
from agent_lore.judge.grokcli import GrokCLIJudge
from agent_lore.judge.questions import STANDARD_QUESTIONS

def _runner(stdout: str, rc: int = 0):
    calls = []
    def run(cmd, timeout_s):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, rc, stdout=stdout, stderr="boom")
    return run, calls

def test_grok_cli_maps_structured_output():
    out = json.dumps({"structuredOutput": {"real_problem": 70, "category": "loop", "cost": "major", "root_cause": "retried"},
                      "usage": {"input_tokens": 22011}, "modelUsage": {"grok-4.7-build": {}}})
    run, calls = _runner(out)
    r = GrokCLIJudge(runner=run).ask("window", STANDARD_QUESTIONS)
    assert r.ok and r.answers == {"real_problem": 0.7, "category": "loop", "cost": 4, "root_cause": "retried"}
    assert r.model == "grok-4.7-build" and r.prompt_tokens == 22011
    assert "--json-schema" in calls[0] and "--always-approve" not in calls[0]

def test_grok_cli_failure_is_recorded_not_raised():
    run, _ = _runner("", rc=2)
    r = GrokCLIJudge(runner=run).ask("w", STANDARD_QUESTIONS)
    assert not r.ok and "exit 2" in r.error
    run, _ = _runner("not json")
    assert not GrokCLIJudge(runner=run).ask("w", STANDARD_QUESTIONS).ok
