import json
import threading
import time
from pathlib import Path

import pytest

from agent_lore.config import Config
from agent_lore.db import connect
from agent_lore.detect import run_rules
from agent_lore.ingest import ingest
from agent_lore.judge.base import JudgeResult
from tests.test_ingest import setup_db


def test_score_model_metrics():
    from agent_lore.eval.sweep import score_model

    labels = {
        "a": {"real_problem": 1.0, "category": "loop", "cost": 3},
        "b": {"real_problem": 0.0, "category": "not-a-problem", "cost": 1},
    }
    answers = {
        "a": {"real_problem": 0.9, "category": "loop", "cost": 4},
        "b": {"real_problem": 0.2, "category": "other", "cost": 1},
    }
    m = score_model(answers, labels, ok_count=2, total=2)
    assert m["agreement"] == 1.0 and m["category_acc"] == 0.5 and m["cost_mae"] == 0.5 and m["json_valid"] == 1.0
    assert abs(m["brier"] - (0.1**2 + 0.2**2) / 2) < 1e-9


def test_score_model_skips_null_category_and_cost():
    from agent_lore.eval.sweep import score_model

    labels = {"a": {"real_problem": 1.0, "category": None, "cost": None}}
    answers = {"a": {"real_problem": 0.8, "category": "loop", "cost": 2}}
    m = score_model(answers, labels, ok_count=1, total=2)
    assert m["json_valid"] == 0.5
    assert m["agreement"] == 1.0
    assert m["category_acc"] is None and m["cost_mae"] is None
    assert abs(m["brier"] - 0.04) < 1e-9


def test_sample_stratifies_round_robin_and_caps_session():
    from agent_lore.eval.sample import select_flags

    flags = []
    for rule in ("tool_error", "path_guess", "user_correction"):
        for i in range(8):
            flags.append({
                "rule": rule, "sid": f"s{i}", "turn_from": i, "turn_to": i, "window": "kept",
            })
    for i in range(6):
        flags.append({
            "rule": "tool_error", "sid": "hot", "turn_from": 100 + i, "turn_to": 100 + i, "window": "kept",
        })
    flags.append({"rule": "tool_error", "sid": "empty", "turn_from": 1, "turn_to": 1, "window": "  "})
    picked = select_flags(flags, n=5, seed=7, max_per_session=3)
    counts: dict[str, int] = {}
    for flag in picked:
        counts[flag["rule"]] = counts.get(flag["rule"], 0) + 1
        assert str(flag["window"]).strip()
    assert counts == {"path_guess": 2, "tool_error": 2, "user_correction": 1}
    assert sum(1 for flag in picked if flag["sid"] == "hot") <= 3
    assert all(flag["sid"] != "empty" for flag in picked)


def test_sample_windows_nonempty_scrubbed_and_capped(tmp_path):
    from agent_lore.eval.sample import sample_windows

    cfg = setup_db(tmp_path)
    ingest(cfg)
    run_rules(cfg)
    path = sample_windows(cfg, n=12, seed=7)
    assert path.parent == cfg.data_dir / "eval"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert rows
    bad = [row["id"] for row in rows if "ghp_" in row["window"] or not row["window"].strip() or ">>> " not in row["window"]]
    assert bad == []
    flagged = [row for row in rows if row["rule"] != "control"]
    assert len(flagged) <= 3
    assert len(flagged) == len({row["sid"] for row in flagged}) or len({row["sid"] for row in flagged}) == 1
    per_sid: dict[str, int] = {}
    for row in flagged:
        per_sid[row["sid"]] = per_sid.get(row["sid"], 0) + 1
    assert all(n <= 3 for n in per_sid.values())
    assert {row["rule"] for row in flagged} == {"path_guess", "tool_error", "user_correction"}
    controls = [row for row in rows if row["rule"] == "control"]
    con = connect(cfg)
    spans = con.execute("SELECT sid, turn_from, turn_to FROM flags").fetchall()
    assistants = con.execute("SELECT sid, seq FROM turns WHERE role = 'assistant'").fetchall()
    con.close()
    eligible = 0
    for sid, seq in assistants:
        if any(s == sid and int(a) <= int(seq) <= int(b) for s, a, b in spans):
            continue
        eligible += 1
    assert len(controls) == min(12 // 6, eligible)
    assert all(row["turn_from"] == row["turn_to"] for row in controls)
    again = sample_windows(cfg, n=12, seed=7)
    assert again.read_text(encoding="utf-8") == path.read_text(encoding="utf-8")


def test_consensus_mean_and_disputed():
    from agent_lore.eval.sample import consensus_of

    agreed = consensus_of([
        {"real_problem": 0.2, "category": "loop", "cost": 2},
        {"real_problem": 0.8, "category": "loop", "cost": 2},
    ])
    assert agreed == {"real_problem": 0.5, "category": "loop", "cost": 2, "disputed": False}
    split = consensus_of([
        {"real_problem": 0.1, "category": "loop", "cost": 4},
        {"real_problem": 0.1, "category": "other", "cost": 4},
    ])
    assert split["category"] is None and split["cost"] == 4 and split["disputed"] is True
    assert split["real_problem"] == 0.1
    cost = consensus_of([
        {"real_problem": 1.0, "category": "loop", "cost": 1},
        {"real_problem": 0.0, "category": "loop", "cost": 5},
    ])
    assert cost["cost"] is None and cost["category"] == "loop" and cost["disputed"] is True
    assert cost["real_problem"] == 0.5
    failed = consensus_of([{"real_problem": 0.4, "category": "loop", "cost": 1}, None])
    assert failed == {"real_problem": None, "category": None, "cost": None, "disputed": True}


class _CountingJudge:
    def __init__(self, name: str, answers: dict | None = None, fail_ids: set[str] | None = None):
        self.name = name
        self.answers = answers or {"real_problem": 0.4, "category": "loop", "cost": 2, "root_cause": "none"}
        self.fail_ids = fail_ids or set()
        self.seen: list[str] = []
        self.inflight = 0
        self.max_inflight = 0
        self._lock = threading.Lock()

    def ask(self, window: str, questions: list) -> JudgeResult:
        del questions
        with self._lock:
            self.inflight += 1
            self.max_inflight = max(self.max_inflight, self.inflight)
            self.seen.append(window)
        time.sleep(0.05)
        with self._lock:
            self.inflight -= 1
        if window in self.fail_ids:
            self.fail_ids.remove(window)
            return JudgeResult({}, False, "boom", 0.01, self.name)
        return JudgeResult(dict(self.answers), True, None, 0.05, self.name)


def _evalset(tmp_path: Path, n: int = 2) -> Path:
    path = tmp_path / "eval" / "evalset-test.jsonl"
    path.parent.mkdir(parents=True)
    rows = []
    for i in range(n):
        rows.append({
            "id": f"id-{i}",
            "rule": "tool_error",
            "sid": "s",
            "turn_from": i,
            "turn_to": i,
            "window": f"w{i}",
        })
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def test_label_cache_skips_done_and_retries_failures(tmp_path, monkeypatch):
    from agent_lore.eval.sample import label_reference

    def _no_subprocess(*args, **kwargs):
        raise AssertionError("subprocess")

    monkeypatch.setattr("subprocess.run", _no_subprocess)
    cfg = Config(machine="laptop", data_dir=tmp_path / "data", dev_roots=[])
    evalset = _evalset(tmp_path, 2)
    a = _CountingJudge("z-ai/glm-5.3-flash", {"real_problem": 0.2, "category": "loop", "cost": 3, "root_cause": "none"})
    b = _CountingJudge(
        "x-ai/grok-4.7",
        {"real_problem": 0.8, "category": "other", "cost": 3, "root_cause": "none"},
        fail_ids={"w1"},
    )
    out = label_reference(cfg, evalset, [a, b])
    assert out == evalset.with_name("labels-reference.jsonl")
    assert sorted(a.seen) == ["w0", "w1"]
    assert sorted(b.seen) == ["w0", "w1"]
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [row["id"] for row in rows] == ["id-0", "id-1"]
    assert "window" not in rows[0] and "w0" not in out.read_text(encoding="utf-8")
    first = rows[0]["consensus"]
    assert first["real_problem"] == pytest.approx(0.5)
    assert first["category"] is None and first["cost"] == 3 and first["disputed"] is True
    assert rows[1]["consensus"]["disputed"] is True
    assert rows[1]["consensus"]["real_problem"] is None
    label_reference(cfg, evalset, [a, b])
    assert sorted(a.seen) == ["w0", "w1"]
    assert sorted(b.seen) == ["w0", "w1", "w1"]
    label_reference(cfg, evalset, [a, b])
    assert sorted(b.seen) == ["w0", "w1", "w1"]
    cache = (tmp_path / "eval" / "judge-cache.jsonl").read_text(encoding="utf-8")
    assert "w0" not in cache and "w1" not in cache


def test_label_parallelism_is_capped_at_four(tmp_path):
    from agent_lore.eval.sample import label_reference

    cfg = Config(machine="laptop", data_dir=tmp_path / "data", dev_roots=[])
    evalset = _evalset(tmp_path, 8)
    judge = _CountingJudge("only")
    label_reference(cfg, evalset, [judge])
    assert judge.max_inflight > 1
    assert judge.max_inflight <= 4


def test_reference_judges_are_glm_openrouter_and_grok_cli(monkeypatch):
    from agent_lore.eval.sample import OPENROUTER_URL, default_reference_judges
    from agent_lore.judge.grokcli import GrokCLIJudge

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    glm, grok = default_reference_judges()
    assert (glm.model, glm.base_url, glm.api_key) == ("z-ai/glm-5.3-flash", OPENROUTER_URL, "test-key")
    assert glm.extra_body == {"max_tokens": 2000, "reasoning": {"effort": "low"}}
    assert isinstance(grok, GrokCLIJudge) and grok.name == "grok-cli"


def test_recommend_smallest_within_band():
    from agent_lore.eval.sweep import recommend

    rows = [
        {"judge": "big", "agreement": 0.90, "json_valid": 1.0, "memory_gib": 20.0},
        {"judge": "mid", "agreement": 0.88, "json_valid": 0.99, "memory_gib": 8.0},
        {"judge": "tiny", "agreement": 0.80, "json_valid": 1.0, "memory_gib": 2.0},
        {"judge": "broken", "agreement": 0.99, "json_valid": 0.97, "memory_gib": 1.0},
        {"judge": "jev", "agreement": 0.91, "json_valid": 1.0, "memory_gib": None},
    ]
    assert recommend(rows) == "mid"
    assert recommend([
        {"judge": "tiny", "agreement": 0.5, "json_valid": 1.0, "memory_gib": 1.0},
        {"judge": "jev", "agreement": 0.9, "json_valid": 1.0, "memory_gib": None},
    ]) == "jev"
    assert recommend([{"judge": "x", "agreement": 0.9, "json_valid": 0.5, "memory_gib": 1.0}]) is None
    assert recommend([
        {"judge": "b", "agreement": 0.90, "json_valid": 1.0, "memory_gib": 4.0},
        {"judge": "a", "agreement": 0.90, "json_valid": 1.0, "memory_gib": 4.0},
    ]) == "a"


def test_memory_from_ps_json_else_text():
    from agent_lore.eval.sweep import estimate_memory

    calls: list[tuple[str, ...]] = []

    def fake(*args: str) -> str:
        calls.append(args)
        if args == ("ps", "--json"):
            return json.dumps([
                {"identifier": "other", "sizeBytes": 10},
                {"identifier": "judge-under-test", "sizeBytes": 2 * 1024**3},
            ])
        raise AssertionError(args)

    assert estimate_memory(fake) == pytest.approx(2.0)
    assert calls == [("ps", "--json")]

    calls.clear()

    def text_only(*args: str) -> str:
        calls.append(args)
        if args == ("ps", "--json"):
            return "not-json"
        if args == ("ps",):
            return "IDENTIFIER SIZEBYTES\njudge-under-test  1.50 GB\n"
        raise AssertionError(args)

    assert estimate_memory(text_only) == pytest.approx(1.5 * 1000**3 / 1024**3)


def test_sweep_lms_is_sequential_cached_and_unloads(tmp_path, monkeypatch):
    from agent_lore.eval import sweep as sweep_mod

    calls: list[tuple[str, ...]] = []

    def fake_lms(*args: str) -> str:
        calls.append(tuple(args))
        if args[:1] == ("ps",) and "--json" in args:
            return json.dumps([{"identifier": "judge-under-test", "sizeBytes": 5 * 1024**3}])
        return ""

    monkeypatch.setattr(sweep_mod, "_lms", fake_lms)
    asks = {"n": 0, "cur": 0, "max": 0}
    lock = threading.Lock()

    class FakeJudge:
        def __init__(self, base_url, model, **kwargs):
            self.base_url = base_url
            self.model = model
            self.name = model
            self.kwargs = kwargs

        def ask(self, window, questions):
            del questions
            with lock:
                asks["n"] += 1
                asks["cur"] += 1
                asks["max"] = max(asks["max"], asks["cur"])
            time.sleep(0.05)
            with lock:
                asks["cur"] -= 1
            return JudgeResult(
                {"real_problem": 0.9, "category": "loop", "cost": 3, "root_cause": "none"},
                True, None, 0.05, self.model,
            )

    monkeypatch.setattr(sweep_mod, "LMStudioJudge", FakeJudge)
    cfg = Config(machine="laptop", data_dir=tmp_path / "data", dev_roots=[], lmstudio_url="http://lms.example/v1")
    evalset = _evalset(tmp_path, 4)
    for i, row in enumerate(json.loads(line) for line in evalset.read_text().splitlines()):
        row["window"] = f"SENTINEL_WINDOW_{i}"
    evalset.write_text("".join(json.dumps({**row, "window": f"SENTINEL_WINDOW_{i}"}) + "\n"
                               for i, row in enumerate(json.loads(line) for line in evalset.read_text().splitlines())),
                       encoding="utf-8")
    labels = evalset.with_name("labels-reference.jsonl")
    label_rows = []
    for i in range(4):
        label_rows.append({
            "id": f"id-{i}",
            "consensus": {"real_problem": 1.0, "category": "loop", "cost": 3, "disputed": i == 0},
            "judges": {},
        })
    labels.write_text("".join(json.dumps(row) + "\n" for row in label_rows), encoding="utf-8")
    path = sweep_mod.sweep(cfg, ["lms:qwen/qwen3.5-9b"], evalset, labels, jev=False)
    assert asks["max"] == 1
    assert asks["n"] == 4
    assert ("load", "qwen/qwen3.5-9b", "-c", "24576", "--gpu", "max", "--parallel", "1", "-y", "--identifier", "judge-under-test") in calls
    assert ("unload", "judge-under-test") in calls
    assert calls.index(("load", "qwen/qwen3.5-9b", "-c", "24576", "--gpu", "max", "--parallel", "1", "-y", "--identifier", "judge-under-test")) < calls.index(("unload", "judge-under-test"))
    text = path.read_text(encoding="utf-8")
    jsonl = path.with_suffix(".jsonl").read_text(encoding="utf-8")
    assert "SENTINEL_WINDOW_" not in text and "SENTINEL_WINDOW_" not in jsonl
    assert "lms:qwen/qwen3.5-9b" in text
    assert "5.000" in text or "5.00" in text
    assert "Disputed reference items: 1" in text
    assert "recommended" in text.lower()
    sweep_mod.sweep(cfg, ["lms:qwen/qwen3.5-9b"], evalset, labels, jev=False)
    assert asks["n"] == 4


def test_cli_eval_label_and_sweep(tmp_path, monkeypatch, capsys):
    from agent_lore.cli import main
    from agent_lore.eval import sample as sample_mod
    from agent_lore.eval import sweep as sweep_mod

    cfg_path = tmp_path / "c.toml"
    data = tmp_path / "data"
    cfg_path.write_text(
        f'machine = "laptop"\ndata_dir = "{data.as_posix()}"\ndev_roots = []\n',
        encoding="utf-8",
    )
    evalset = tmp_path / "evalset.jsonl"
    evalset.write_text(json.dumps({"id": "a", "rule": "tool_error", "sid": "s", "turn_from": 1, "turn_to": 1, "window": "hidden"}) + "\n", encoding="utf-8")

    def fake_label(cfg, path, judges=None):
        assert judges is None
        out = Path(path).with_name("labels-reference.jsonl")
        out.write_text(json.dumps({
            "id": "a",
            "judges": {"z-ai/glm-5.3-flash": {"ok": True}, "x-ai/grok-4.7": {"ok": False}},
            "consensus": {"real_problem": None, "category": None, "cost": None, "disputed": True},
        }) + "\n", encoding="utf-8")
        return out

    def fake_sweep(cfg, models, path, labels, jev=False):
        assert models == ["lms:small", "lms:big"] and jev is True
        out = cfg.data_dir / "eval" / "sweep-test.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("table\n", encoding="utf-8")
        return out

    monkeypatch.setattr(sample_mod, "label_reference", fake_label)
    monkeypatch.setattr(sweep_mod, "sweep", fake_sweep)
    with pytest.raises(SystemExit, match="allow-hosted"):
        main(["--config", str(cfg_path), "eval-label", "--evalset", str(evalset)])
    main(["--config", str(cfg_path), "eval-label", "--evalset", str(evalset), "--allow-hosted"])
    label_out = json.loads(capsys.readouterr().out)
    assert label_out["ok"] == 0 and label_out["failed"] == 1 and label_out["disputed"] == 1
    assert "hidden" not in json.dumps(label_out)
    main(["--config", str(cfg_path), "eval-sweep", "--evalset", str(evalset), "--labels", str(evalset), "--models", "lms:small", "lms:big", "--jev", "--allow-hosted"])
    sweep_out = json.loads(capsys.readouterr().out)
    assert sweep_out["path"].endswith("sweep-test.md")
    assert "hidden" not in json.dumps(sweep_out)


def test_balanced_accuracy_punishes_always_no():
    from agent_lore.eval.sweep import score_model
    labels = {str(i): {"real_problem": 1.0 if i < 2 else 0.0, "category": None, "cost": None} for i in range(10)}
    always_no = {k: {"real_problem": 0.0} for k in labels}
    m = score_model(always_no, labels, ok_count=10, total=10)
    assert m["agreement"] == 0.8 and m["recall"] == 0.0 and m["balanced_acc"] == 0.5


def test_auc_rewards_a_judge_that_ranks_well_below_the_cutoff():
    from agent_lore.eval.sweep import score_model
    labels = {f"w{i}": {"real_problem": 1.0 if i < 2 else 0.0} for i in range(6)}
    answers = {f"w{i}": {"real_problem": p} for i, p in enumerate([0.4, 0.3, 0.1, 0.1, 0.2, 0.0])}
    m = score_model(answers, labels, 6, 6)
    assert m["recall"] == 0.0 and m["auc"] == 1.0
