import json
from pathlib import Path


def _forbid(*_args, **_kwargs):
    raise AssertionError("model call")


def _record(judge: str, window_id: str, ok: bool, answers: dict | None = None, error: str | None = None) -> dict:
    return {
        "judge": judge,
        "window_id": window_id,
        "ok": ok,
        "answers": answers or {},
        "error": error,
        "latency_s": 0.1,
        "model": judge,
        "prompt_tokens": 10,
    }


def _fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    folder = tmp_path / "eval"
    folder.mkdir(parents=True)
    evalset = folder / "evalset-tiny.jsonl"
    evalset.write_text("".join(json.dumps(row) + "\n" for row in (
        {"id": "w1", "rule": "retry_loop", "sid": "s", "turn_from": 1, "turn_to": 2, "window": "TEXT_W1"},
        {"id": "w2", "rule": "tool_error", "sid": "s", "turn_from": 3, "turn_to": 3, "window": "TEXT_W2"},
        {"id": "w3", "rule": "control", "sid": "s", "turn_from": 4, "turn_to": 4, "window": "TEXT_W3"},
    )), encoding="utf-8")
    latest = {"real_problem": 0.9, "category": "loop", "cost": 4, "root_cause": "MODEL_ONLY_TOKEN"}
    early = {"real_problem": 0.0, "category": "other", "cost": 1, "root_cause": "MODEL_ONLY_TOKEN"}
    weak = {"real_problem": 0.2, "category": "other", "cost": 1, "root_cause": "MODEL_ONLY_TOKEN"}
    disagree = {"real_problem": 0.0, "category": "loop", "cost": 3, "root_cause": "MODEL_ONLY_TOKEN"}
    outside = {"real_problem": 1.0, "category": "loop", "cost": 5, "root_cause": "MODEL_ONLY_TOKEN"}
    cache = [
        _record("zeta", "w1", True, early),
        _record("zeta", "w1", True, latest),
        _record("zeta", "w2", True, weak),
        _record("zeta", "w2", False, error="boom"),
        _record("zeta", "w3", False, error="boom"),
        _record("aa", "w1", True, latest),
        _record("aa", "w2", True, weak),
        _record("beta", "w1", False, error="boom"),
        _record("beta", "w1", True, disagree),
        _record("beta", "w2", False, error="boom"),
        _record("beta", "w3", True, outside),
        _record("alpha", "w1", False, error="boom"),
        _record("alpha", "w2", False, error="boom"),
        _record("outjudge", "w3", True, outside),
    ]
    (folder / "judge-cache.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in cache), encoding="utf-8")
    labels = tmp_path / "labels"
    labels.mkdir()
    gold = labels / "labels-gold.jsonl"
    gold.write_text("".join(json.dumps(row) + "\n" for row in (
        {"id": "w1", "real_problem": 1.0, "category": "loop", "cost": 3, "labeled_at": "2026-09-28T00:00:00+00:00"},
        {"id": "w2", "real_problem": 0.0, "category": "not-a-problem", "cost": 1, "labeled_at": "2026-09-28T00:00:01+00:00"},
    )), encoding="utf-8")
    reference = labels / "labels-reference.jsonl"
    reference.write_text("".join(json.dumps(row) + "\n" for row in (
        {
            "id": "w1",
            "judges": {"zeta": {"ok": True, "answers": {"root_cause": "MODEL_ONLY_TOKEN"}}},
            "consensus": {"real_problem": 1.0, "category": "loop", "cost": 3, "disputed": False},
        },
        {
            "id": "w2",
            "judges": {"zeta": {"ok": False, "answers": {}, "error": "MODEL_ONLY_TOKEN"}},
            "consensus": {"real_problem": None, "category": None, "cost": None, "disputed": True},
        },
    )), encoding="utf-8")
    return evalset, gold, reference


def _names(text: str) -> list[str]:
    rows = []
    for line in text.splitlines():
        if line.startswith("| ") and not line.startswith("| judge") and not line.startswith("| ---"):
            rows.append(line.split("|")[1].strip())
    return rows


def test_score_rescores_latest_ok_cache_against_gold_and_reference(tmp_path, monkeypatch):
    from agent_lore.eval.score import score_cached

    monkeypatch.setattr("subprocess.run", _forbid)
    evalset, gold, reference = _fixture(tmp_path)
    gold_path = score_cached(evalset, gold)
    gold_text = gold_path.read_text(encoding="utf-8")
    assert gold_path == evalset.parent / "score-labels-gold.md"
    assert "n_labeled: 2" in gold_text
    assert _names(gold_text) == ["aa", "zeta", "beta", "alpha"]
    assert "| aa | 1.0000 | 1.0000 | 0.0250 | 0.5000 | 0.5000 | 1.0000 | 2 |" in gold_text
    assert "| zeta | 1.0000 | 1.0000 | 0.0250 | 0.5000 | 0.5000 | 1.0000 | 2 |" in gold_text
    assert "| beta |  | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.5000 | 2 |" in gold_text
    assert "| alpha |  |  |  |  |  | 0.0000 | 2 |" in gold_text
    assert "outjudge" not in gold_text
    assert "TEXT_W1" not in gold_text
    assert "TEXT_W3" not in gold_text
    assert "MODEL_ONLY_TOKEN" not in gold_text
    assert "w3" not in gold_text

    filtered = score_cached(evalset, gold, judges=["beta", "zeta"])
    assert _names(filtered.read_text(encoding="utf-8")) == ["zeta", "beta"]

    reference_path = score_cached(evalset, reference)
    reference_text = reference_path.read_text(encoding="utf-8")
    assert reference_path == evalset.parent / "score-labels-reference.md"
    assert "n_labeled: 2" in reference_text
    assert _names(reference_text) == ["aa", "zeta", "beta", "alpha"]
    assert "| zeta |  | 1.0000 | 0.0100 | 1.0000 | 1.0000 | 1.0000 | 2 |" in reference_text
    assert "MODEL_ONLY_TOKEN" not in reference_text
    assert "TEXT_W2" not in reference_text


def test_cli_eval_score_prints_and_writes_the_table(tmp_path, monkeypatch, capsys):
    from agent_lore.cli import main

    monkeypatch.setattr("subprocess.run", _forbid)
    evalset, gold, _reference = _fixture(tmp_path)
    cfg = tmp_path / "c.toml"
    data = tmp_path / "data"
    cfg.write_text(
        f'machine = "laptop"\ndata_dir = "{data.as_posix()}"\ndev_roots = []\n',
        encoding="utf-8",
    )
    main([
        "--config", str(cfg), "eval-score",
        "--evalset", str(evalset), "--labels", str(gold), "--judges", "zeta",
    ])
    printed = capsys.readouterr().out
    written = (evalset.parent / "score-labels-gold.md").read_text(encoding="utf-8")
    assert printed == written
    assert _names(printed) == ["zeta"]
    assert "n_labeled: 2" in printed
    assert "TEXT_W1" not in printed
    assert "MODEL_ONLY_TOKEN" not in printed
