from datetime import datetime, timezone

from agent_lore import merge, patterns, proposals
from agent_lore.config import Config
from agent_lore.db import connect
from agent_lore.judge.pipeline import PROMPT_VERSION, ensure_schema

NOW = datetime(2026, 10, 13, 12, tzinfo=timezone.utc)
BRACE = "Brace expansion (unquoted `{` in concatenation with `,`) is not supported."
TRAIL = "parser did not consume trailing input"


def _cfg(tmp_path, **kw):
    return Config(machine="m", data_dir=tmp_path, dev_roots=[], judge_model="judge", **kw)


def _seed(cfg, errors):
    """One confirmed incident per (error, tool_class), each in its own session."""
    con = connect(cfg)
    ensure_schema(con)
    for i, (error, tool_class) in enumerate(errors):
        sid = f"s{i}"
        con.execute("INSERT INTO sessions (sid, agent, machine, project, ended_at) VALUES (?, 'claude_code', 'm', 'app', ?)",
                    [sid, NOW.isoformat()])
        con.execute("INSERT INTO flags VALUES (?, 'tool_error', ?, 3, 3, 2, '{}', ?)", [f"f{i}", sid, NOW])
        con.execute("INSERT INTO tool_calls (sid, call_id, turn_seq, seq, tool_name, tool_class, key_arg, is_error, "
                    "error_text) VALUES (?, 'c', 3, 0, 'Bash', ?, 'x', true, ?)", [sid, tool_class, error])
        con.execute("INSERT INTO incidents (flag_id, judge, prompt_version, confirmed_p, category, cost, confirmed) "
                    "VALUES (?, 'judge', ?, 0.9, 'tool-misuse', 2, true)", [f"f{i}", PROMPT_VERSION])
    con.close()
    return patterns.build(cfg, now=NOW)


def _rows(cfg):
    con = connect(cfg)
    try:
        return patterns.top(con, 10)
    finally:
        con.close()


def _ask(groups, seen=None):
    def ask(cfg, prompt):
        if seen is not None:
            seen.append(prompt)
        return {"groups": groups}
    return ask


def test_two_wordings_of_one_problem_become_one_pattern_that_survives_a_rebuild(tmp_path):
    cfg = _cfg(tmp_path)
    assert _seed(cfg, [(BRACE, "shell")] * 2 + [(TRAIL, "shell")] * 3)["patterns"] == 2
    first, second = _rows(cfg)
    assert first[4] == 3 and second[4] == 2  # TRAIL has more incidents, so it ranks first and becomes canonical
    seen: list = []
    result = merge.run(cfg, ask=_ask([{"members": [0, 1], "summary": "The bash parser refuses it."}], seen), now=NOW)
    assert result == {"groups": 1, "merged": 1, "summaries": 1, "patterns": 1}
    assert "brace expansion" in seen[0] and "trailing input" in seen[0]
    (only,) = _rows(cfg)
    assert only[0] == first[0] and only[4] == 5 and only[5] == 5  # five incidents, five sessions, one pattern
    con = connect(cfg)
    assert con.execute("SELECT aliases FROM patterns").fetchone()[0].startswith("brace expansion")
    assert con.execute("SELECT summary FROM pattern_summaries").fetchone()[0] == "The bash parser refuses it."
    con.close()
    assert patterns.build(cfg, now=NOW)["patterns"] == 1  # a plain rebuild keeps the merge


def test_a_bad_grouping_is_cleaned_not_trusted(tmp_path):
    cfg = _cfg(tmp_path)
    # ranked by score (cost x sessions): brace 4 sessions, edit 3, trail 2
    _seed(cfg, [(BRACE, "shell")] * 4 + [("file has not been read yet", "edit")] * 3 + [(TRAIL, "shell")] * 2)
    rows = _rows(cfg)
    assert [r[2] for r in rows] == ["shell", "edit", "shell"]
    groups = merge.validate(rows, {"groups": [
        {"members": [0, 1, 2, 9, -1, "x"], "summary": "mixed tool classes, junk numbers"},
        {"members": [0], "summary": "listed twice"},
    ]})
    assert groups == [([0, 2], "mixed tool classes, junk numbers"), ([1], "")]  # edit split off, 0 not reused


def test_nothing_to_merge_or_no_model_is_a_no_op(tmp_path):
    cfg = _cfg(tmp_path)
    assert merge.run(cfg, ask=_ask([]), now=NOW) == {"groups": 0, "merged": 0, "summaries": 0}
    assert "skipped" in merge.run(Config(machine="m", data_dir=tmp_path, dev_roots=[]), ask=_ask([]))


def test_a_proposal_for_a_merged_away_pattern_still_holds_the_canonical_one(tmp_path):
    cfg = _cfg(tmp_path)
    _seed(cfg, [(BRACE, "shell")] * 2 + [(TRAIL, "shell")] * 3)
    alias = _rows(cfg)[1][0]
    proposals.save(cfg, {"id": "old", "pattern_id": alias, "created_at": NOW.isoformat(), "status": "rejected",
                         "reason": "no", "kind": "rule", "target": {"repo": "r", "path": "p", "scope": "g", "agents": []},
                         "title": "t", "text": "x", "rationale": "", "evidence": {}, "success_check": {}})
    merge.run(cfg, ask=_ask([{"members": [0, 1], "summary": "s"}]), now=NOW)
    assert proposals.propose(cfg, ask=lambda c, p: {}, now=NOW)["drafted"] == []  # rejected once, not asked again


def test_the_report_shows_the_summary_and_how_many_wordings_were_merged(tmp_path):
    from agent_lore.report import _patterns
    cfg = _cfg(tmp_path)
    _seed(cfg, [(BRACE, "shell")] * 2 + [(TRAIL, "shell")] * 3)
    merge.run(cfg, ask=_ask([{"members": [0, 1], "summary": "The bash parser refuses it."}]), now=NOW)
    con = connect(cfg)
    out = "\n".join(_patterns(con))
    assert "(+1 merged)" in out and "What they are:" in out and "The bash parser refuses it." in out


def test_two_rules_flagging_one_moment_are_one_incident(tmp_path):
    cfg = _cfg(tmp_path)
    _seed(cfg, [(BRACE, "shell")] * 2)
    con = connect(cfg)
    for i in range(2):  # the same moments, also flagged by another rule and judged real
        con.execute("INSERT INTO flags VALUES (?, 'permission_denied', ?, 3, 3, 2, '{}', ?)", [f"g{i}", f"s{i}", NOW])
        con.execute("INSERT INTO incidents (flag_id, judge, prompt_version, confirmed_p, category, cost, confirmed) "
                    "VALUES (?, 'judge', ?, 0.9, 'tool-misuse', 2, true)", [f"g{i}", PROMPT_VERSION])
    con.close()
    built = patterns.build(cfg, now=NOW)
    assert built["incidents"] == 2  # four flags, two moments
    (row,) = _rows(cfg)
    assert row[4] == 2 and row[5] == 2
    con = connect(cfg)
    assert con.execute("SELECT count(*) FROM pattern_incidents").fetchone()[0] == 2
