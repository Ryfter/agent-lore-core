import json

from agent_lore import distill
from agent_lore.config import Config
from agent_lore.db import connect
from agent_lore.judge.base import JudgeResult


def _cfg(tmp_path):
    return Config(machine="archive-host", data_dir=tmp_path, dev_roots=[])


def _seed(cfg, sids=("a", "b", "c")):
    con = connect(cfg)
    for sid in sids:
        con.execute("INSERT INTO sessions (sid, agent, machine, n_turns) VALUES (?, 'claude_code', 'archive-host', 10)", [sid])
        for seq in range(10):
            con.execute("INSERT INTO turns (sid, seq, role, text) VALUES (?, ?, 'assistant', ?)", [sid, seq, f"{sid} step {seq}"])
        con.execute("INSERT INTO flags (flag_id, rule, sid, turn_from, turn_to, severity, evidence) "
                    "VALUES (?, 'tool_error', ?, 4, 4, 2, '{}')", [f"f-{sid}", sid])
    con.close()


class Fixed:
    def __init__(self, name, ps):
        self.name = name
        self.ps = ps  # window text -> p
        self.seen = []

    def ask(self, window, questions):
        self.seen.append(window)
        p = next(v for k, v in self.ps.items() if k in window)
        return JudgeResult({"real_problem": p, "category": "loop" if p >= 0.5 else "not-a-problem", "cost": 2,
                            "root_cause": "x"}, True, None, 0.0, self.name)


def test_export_leaves_out_the_gold_sets_sessions(tmp_path):
    cfg = _cfg(tmp_path)
    _seed(cfg)
    evalset = tmp_path / "evalset.jsonl"
    evalset.write_text(json.dumps({"id": "x", "sid": "b"}) + "\n")
    rows = distill.read_jsonl(distill.export(cfg, 10, [evalset]))
    assert rows and "b" not in {row["sid"] for row in rows}


def test_label_escalates_unsure_windows_and_dataset_uses_the_last_answer(tmp_path):
    windows = tmp_path / "windows.jsonl"
    windows.write_text("".join(json.dumps({"id": f"w{i}", "sid": f"s{i}", "window": f"WIN{i}"}) + "\n" for i in range(3)))
    jev = Fixed("jev", {"WIN0": 0.1, "WIN1": 0.6, "WIN2": 0.7})
    grok = Fixed("grok", {"WIN1": 0.9, "WIN2": 0.2})
    summary = distill.label(windows, 0.4, first=jev, second=grok, workers=1)
    assert summary == {"windows": 3, "first_ok": 3, "escalated": 2, "second_ok": 2}
    assert not any("WIN0" in w for w in grok.seen)
    assert distill.label(windows, 0.4, first=jev, second=grok, workers=1)["escalated"] == 2
    assert len(jev.seen) == 3  # cached: nothing is asked twice

    result = distill.dataset(windows, tmp_path / "out", val_share=0.0)
    assert (result["train"], result["skipped"]) == (3, 0)
    examples = [json.loads(line) for line in (tmp_path / "out" / "train.jsonl").read_text().splitlines()]
    replies = {e["messages"][0]["content"][-4:]: json.loads(e["messages"][1]["content"]) for e in examples}
    assert replies["WIN0"] == {"real_problem": 10, "category": "not-a-problem", "cost": "trivial", "root_cause": "none"}
    assert replies["WIN1"]["cost"] == "minor"
    assert replies["WIN1"]["real_problem"] == 90 and replies["WIN2"]["real_problem"] == 20  # Grok's answer wins


def test_dataset_skips_unsure_windows_grok_has_not_answered(tmp_path):
    windows = tmp_path / "windows.jsonl"
    windows.write_text(json.dumps({"id": "w0", "sid": "s0", "window": "WIN0"}) + "\n")
    distill.label(windows, 0.4, first=Fixed("jev", {"WIN0": 0.6}),
                  second=type("Down", (), {"name": "grok", "ask": lambda self, w, q: JudgeResult({}, False, "exit 1", 0, "g")})(),
                  workers=1)
    assert distill.dataset(windows, tmp_path / "out")["skipped"] == 1
