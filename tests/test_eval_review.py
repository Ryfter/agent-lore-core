import json
from pathlib import Path


def _eval_rows() -> list[dict]:
    # a and c are the disputed pair; b sits between them in the file so a
    # correct order is a, c, b rather than file order.
    return [
        {"id": "a", "rule": "tool_error", "sid": "s", "turn_from": 1, "turn_to": 1, "window": "TEXT_A"},
        {"id": "b", "rule": "retry_loop", "sid": "s", "turn_from": 2, "turn_to": 2, "window": "TEXT_B"},
        {"id": "c", "rule": "control", "sid": "s", "turn_from": 3, "turn_to": 3, "window": "TEXT_C"},
    ]


def _write_evalset(tmp_path: Path) -> Path:
    path = tmp_path / "set" / "evalset-tiny.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in _eval_rows()), encoding="utf-8")
    return path


def _write_reference(evalset: Path) -> Path:
    rows = [
        {
            "id": "a",
            "judges": {"ref-model": {"ok": True, "answers": {"root_cause": "MODEL_ONLY_TOKEN"}}},
            "consensus": {"real_problem": 0.4, "category": "loop", "cost": 2, "disputed": True},
        },
        {
            "id": "b",
            "judges": {"ref-model": {"ok": True, "answers": {"root_cause": "MODEL_ONLY_TOKEN"}}},
            "consensus": {"real_problem": 0.1, "category": "other", "cost": 1, "disputed": False},
        },
        {
            "id": "c",
            "judges": {"ref-model": {"ok": False, "answers": {"root_cause": "MODEL_ONLY_TOKEN"}}},
            "consensus": {"real_problem": None, "category": None, "cost": None, "disputed": True},
        },
    ]
    path = evalset.with_name("labels-reference.jsonl")
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _drive(answers: list[str], height: int = 24):
    printed: list[str] = []
    prompts: list[str] = []
    pending = iter(answers)

    def print_fn(text: str = "") -> None:
        printed.append(text)

    def input_fn(prompt: str = "") -> str:
        prompts.append(prompt)
        try:
            return next(pending)
        except StopIteration as exc:
            raise AssertionError(f"unexpected prompt {prompt!r}") from exc

    return printed, prompts, print_fn, input_fn, (lambda: height)


def test_review_disputed_first_quit_shows_window_but_hides_model_answers(tmp_path):
    from agent_lore.eval.review import review

    evalset = _write_evalset(tmp_path)
    labels = _write_reference(evalset)
    printed, prompts, print_fn, input_fn, height_fn = _drive(["q"])
    out = review(evalset, labels=labels, input_fn=input_fn, print_fn=print_fn, height_fn=height_fn)

    assert out == evalset.parent / "labels-gold.jsonl"
    assert not out.exists()
    assert prompts == ["Real problem? [y]es/[n]o/[s]kip/[b]ack/[q]uit "]
    shown = "\n".join(printed)
    assert "\x1b[2J" in shown
    assert "1/3  rule=tool_error" in shown
    assert "TEXT_A" in shown
    assert "TEXT_B" not in shown
    assert "TEXT_C" not in shown
    assert "MODEL_ONLY_TOKEN" not in shown


def _gold_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_review_no_appends_not_a_problem_and_resume_skips_it(tmp_path):
    from agent_lore.eval.review import review

    evalset = _write_evalset(tmp_path)
    labels = _write_reference(evalset)
    gold = evalset.parent / "labels-gold.jsonl"
    _printed, _prompts, print_fn, input_fn, height_fn = _drive(["bogus", "n", "q"])
    seen: list[str] = []

    def live_input(prompt: str = "") -> str:
        if prompt.startswith("Real problem?") and sum(item.startswith("Real problem?") for item in seen) == 2:
            rows = _gold_rows(gold)
            assert [row["id"] for row in rows] == ["a"]
            assert rows[0]["real_problem"] == 0.0 and type(rows[0]["real_problem"]) is float
            assert rows[0]["category"] == "not-a-problem"
            assert rows[0]["cost"] == 1 and type(rows[0]["cost"]) is int
            assert list(rows[0]) == ["id", "real_problem", "category", "cost", "labeled_at"]
        seen.append(prompt)
        return input_fn(prompt)

    out = review(evalset, labels=labels, input_fn=live_input, print_fn=print_fn, height_fn=height_fn)
    assert out == gold
    assert [row["id"] for row in _gold_rows(gold)] == ["a"]

    printed2, prompts2, print_fn2, input_fn2, height_fn2 = _drive(["no", "q"])
    review(evalset, labels=labels, input_fn=input_fn2, print_fn=print_fn2, height_fn=height_fn2)
    shown2 = "\n".join(printed2)
    assert "1/2  rule=control" in shown2
    assert "TEXT_A" not in shown2
    assert "TEXT_C" in shown2
    assert "MODEL_ONLY_TOKEN" not in shown2
    rows = _gold_rows(gold)
    assert [row["id"] for row in rows] == ["a", "c"]
    assert rows[0]["category"] == "not-a-problem"
    assert rows[1]["real_problem"] == 0.0
    assert rows[1]["category"] == "not-a-problem"
    assert rows[1]["cost"] == 1
    assert rows[1]["labeled_at"].endswith("+00:00")
    assert "b" not in {row["id"] for row in rows}
    assert prompts2[0].startswith("Real problem? [y]es/[n]o/[s]kip/[b]ack/[q]uit")


def test_review_yes_stores_numbered_category_and_cost(tmp_path):
    from agent_lore.eval.review import review

    evalset = tmp_path / "set" / "evalset-tiny.jsonl"
    evalset.parent.mkdir(parents=True)
    evalset.write_text(json.dumps({
        "id": "only", "rule": "path_guess", "sid": "s", "turn_from": 1, "turn_to": 1, "window": "TEXT_ONLY",
    }) + "\n", encoding="utf-8")
    printed, _prompts, print_fn, input_fn, height_fn = _drive(["y", "0", "2", "9", "4"])
    out = tmp_path / "custom-gold.jsonl"
    returned = review(evalset, out=out, input_fn=input_fn, print_fn=print_fn, height_fn=height_fn)
    assert returned == out
    rows = _gold_rows(out)
    assert len(rows) == 1
    assert rows[0]["id"] == "only"
    assert rows[0]["real_problem"] == 1.0 and type(rows[0]["real_problem"]) is float
    assert rows[0]["category"] == "wrong-assumption"
    assert rows[0]["cost"] == 4 and type(rows[0]["cost"]) is int
    shown = "\n".join(printed)
    assert "  1 path-guess" in shown
    assert "  2 wrong-assumption" in shown
    assert "trivial" in shown and "severe" in shown
    assert "TEXT_ONLY" in shown


def test_review_skip_does_not_record_and_moves_on(tmp_path):
    from agent_lore.eval.review import review

    evalset = _write_evalset(tmp_path)
    labels = _write_reference(evalset)
    _printed, _prompts, print_fn, input_fn, height_fn = _drive(["s", "n", "q"])
    out = review(evalset, labels=labels, input_fn=input_fn, print_fn=print_fn, height_fn=height_fn)
    assert [row["id"] for row in _gold_rows(out)] == ["c"]


def test_review_pages_when_window_is_taller_than_the_terminal(tmp_path):
    from agent_lore.eval.review import review

    evalset = tmp_path / "set" / "evalset-tiny.jsonl"
    evalset.parent.mkdir(parents=True)
    window = "\n".join(f"LINE_{i}" for i in range(7))
    evalset.write_text(json.dumps({
        "id": "long", "rule": "loop", "sid": "s", "turn_from": 1, "turn_to": 1, "window": window,
    }) + "\n", encoding="utf-8")
    printed: list[str] = []
    snapshots: list[tuple[str, str]] = []

    def print_fn(text: str = "") -> None:
        printed.append(text)

    def input_fn(prompt: str = "") -> str:
        snapshots.append((prompt, "\n".join(printed)))
        if prompt.startswith("-- more"):
            return ""
        if prompt.startswith("Real problem?"):
            return "q"
        raise AssertionError(f"unexpected prompt {prompt!r}")

    review(evalset, input_fn=input_fn, print_fn=print_fn, height_fn=lambda: 6)
    assert snapshots[0][0].startswith("-- more")
    first = snapshots[0][1]
    assert "LINE_0" in first
    assert "LINE_4" not in first
    assert "LINE_6" not in first
    assert any(prompt.startswith("Real problem?") for prompt, _ in snapshots)
    full = "\n".join(printed)
    assert "LINE_6" in full
    assert "1/1  rule=loop" in full
    assert not (evalset.parent / "labels-gold.jsonl").exists()


def test_cli_eval_review_forwards_paths(tmp_path, monkeypatch, capsys):
    from agent_lore.cli import main
    import agent_lore.eval.review as review_mod

    cfg = tmp_path / "c.toml"
    data = tmp_path / "data"
    cfg.write_text(
        f'machine = "laptop"\ndata_dir = "{data.as_posix()}"\ndev_roots = []\n',
        encoding="utf-8",
    )
    evalset = _write_evalset(tmp_path)
    labels = _write_reference(evalset)
    out = tmp_path / "gold.jsonl"
    captured = {}

    def fake(evalset, labels=None, out=None, input_fn=input, print_fn=print, height_fn=None):
        captured["evalset"] = Path(evalset)
        captured["labels"] = None if labels is None else Path(labels)
        captured["out"] = None if out is None else Path(out)
        captured["input_is_input"] = input_fn is input
        captured["print_is_print"] = print_fn is print
        del height_fn
        Path(out).write_text(json.dumps({
            "id": "a", "real_problem": 0.0, "category": "not-a-problem", "cost": 1, "labeled_at": "t",
        }) + "\n", encoding="utf-8")
        return Path(out)

    monkeypatch.setattr(review_mod, "review", fake)
    main([
        "--config", str(cfg), "eval-review",
        "--evalset", str(evalset), "--labels", str(labels), "--out", str(out),
    ])
    payload = json.loads(capsys.readouterr().out)
    assert captured["evalset"] == evalset
    assert captured["labels"] == labels
    assert captured["out"] == out
    assert captured["input_is_input"] is True
    assert captured["print_is_print"] is True
    assert payload["path"] == str(out)
    assert payload["rows"] == 1
    assert "TEXT_A" not in json.dumps(payload)
    assert "MODEL_ONLY_TOKEN" not in json.dumps(payload)


def test_back_relabels_previous_window_and_latest_answer_wins(tmp_path):
    from agent_lore.eval.review import gold_status, review

    evalset = _write_evalset(tmp_path)
    _printed, _prompts, print_fn, input_fn, height_fn = _drive(["n", "b", "y", "1", "3", "q"])
    gold = review(evalset, input_fn=input_fn, print_fn=print_fn, height_fn=height_fn)
    rows = _gold_rows(gold)
    assert [row["id"] for row in rows] == ["a", "a"]
    assert rows[-1]["real_problem"] == 1.0
    status = gold_status(evalset, gold)
    assert status == {**status, "total": 3, "labeled": 1, "real": 1, "not_real": 0, "remaining": 2}


def test_back_with_no_history_stays_on_window(tmp_path):
    from agent_lore.eval.review import review

    evalset = _write_evalset(tmp_path)
    printed, _prompts, print_fn, input_fn, height_fn = _drive(["b", "q"])
    review(evalset, input_fn=input_fn, print_fn=print_fn, height_fn=height_fn)
    assert "Nothing to go back to in this session." in printed


def test_cli_gold_status_uses_newest_evalset(tmp_path, capsys):
    from agent_lore.cli import main

    data = tmp_path / "data"
    eval_dir = data / "eval"
    eval_dir.mkdir(parents=True)
    body = "".join(json.dumps(row) + "\n" for row in _eval_rows())
    (eval_dir / "evalset-20260101.jsonl").write_text(body, encoding="utf-8")
    newest = eval_dir / "evalset-20260928.jsonl"
    newest.write_text(body, encoding="utf-8")
    (eval_dir / "labels-gold.jsonl").write_text(json.dumps({
        "id": "b", "real_problem": 1.0, "category": "x", "cost": 2, "labeled_at": "t",
    }) + "\n", encoding="utf-8")
    cfg = tmp_path / "c.toml"
    cfg.write_text(f'machine = "laptop"\ndata_dir = "{data.as_posix()}"\ndev_roots = []\n', encoding="utf-8")
    main(["--config", str(cfg), "gold", "--status"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["evalset"] == str(newest)
    assert (payload["labeled"], payload["real"], payload["remaining"]) == (1, 1, 2)
