from importlib.resources import files

import duckdb

_SQL = files("agent_lore.rules").joinpath("retry_loop.sql").read_text(encoding="utf-8")


def _run(calls: list[tuple]) -> list[tuple]:
    con = duckdb.connect()
    con.execute("""CREATE TABLE tool_calls (sid VARCHAR, seq INTEGER, turn_seq INTEGER, tool_name VARCHAR,
                   key_arg VARCHAR, is_error BOOLEAN, error_text VARCHAR)""")
    con.executemany("INSERT INTO tool_calls VALUES (?, ?, ?, ?, ?, ?, ?)", calls)
    return con.execute(_SQL).fetchall()


def test_repeated_successful_edits_are_not_a_retry_loop():
    calls = [("s", i, i, "Edit", "/f.py", False, None) for i in range(5)]
    assert _run(calls) == []


def test_same_target_failing_again_after_a_read_is_flagged():
    calls = [
        ("s", 0, 10, "Edit", "/f.py", True, "File has not been read yet."),
        ("s", 1, 11, "Read", "/f.py", False, None),
        ("s", 2, 12, "Edit", "/f.py", True, "File has not been read yet."),
    ]
    rows = _run(calls)
    assert [(sid, a, b) for sid, a, b, _sev, _ev in rows] == [("s", 10, 12)]


def test_failures_far_apart_or_on_other_targets_are_not_flagged():
    calls = [("s", 0, 0, "Bash", "make", True, "x"), ("s", 11, 11, "Bash", "make", True, "x"),
             ("s", 12, 12, "Bash", "make test", True, "y"), ("t", 13, 13, "Bash", "make", True, "x")]
    assert _run(calls) == []
