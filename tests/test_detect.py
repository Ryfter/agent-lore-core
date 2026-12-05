from tests.test_ingest import setup_db
from agent_lore.ingest import ingest
from agent_lore.detect import run_rules, build_window
from agent_lore.db import connect
def test_rules_and_window(tmp_path):
    cfg = setup_db(tmp_path); ingest(cfg)
    c = run_rules(cfg)
    assert c["tool_error"] == 1 and c["path_guess"] == 1 and c["user_correction"] == 3 and c["retry_loop"] == 0
    assert run_rules(cfg)["tool_error"] == 0
    con = connect(cfg)
    wrong = con.execute("select seq from turns where text like '%wrong file%'").fetchone()[0]
    prev = con.execute("select seq, role from turns where seq < ? and role <> 'system' order by seq desc limit 1", [wrong]).fetchone()
    assert prev[1] == "assistant"
    flagged = con.execute("select turn_from, turn_to from flags where rule = 'user_correction'").fetchall()
    assert (prev[0], wrong) in flagged
    assert con.execute("select count(*) from turns where seq > ? and seq < ? and role = 'system'", [prev[0], wrong]).fetchone()[0] >= 1
    injected = {row[0] for row in con.execute("select seq from turns where user_kind = 'injected'").fetchall()}
    assert injected and injected.isdisjoint({row[1] for row in flagged})
    curly = con.execute("select text, seq from turns where text like '%not what I asked%'").fetchone()
    assert "\u2019" in curly[0]
    assert any(row[1] == curly[1] for row in flagged)
    mid = con.execute("select seq from turns where text like '%wrong about the path%'").fetchone()[0]
    assert any(row[1] == mid for row in flagged)
    ship = con.execute("select seq from turns where text = 'Ship it.'").fetchone()[0]
    assert all(row[1] != ship for row in flagged)
    sid, a, b = con.execute("select sid, turn_from, turn_to from flags where rule='path_guess'").fetchone()
    w = build_window(con, sid, a, b)
    assert "Read(/Users/user/Dev/ProjectA/src/foo.py) [ERROR]" in w and ">>> " in w
def test_window_text_is_scrubbed(tmp_path):
    cfg = setup_db(tmp_path); ingest(cfg); con = connect(cfg)
    sid = con.execute("select sid from sessions").fetchone()[0]
    w = build_window(con, sid, 0, 0)
    assert "ghp_" not in w and "[REDACTED]" in w
def test_reingest_drops_stale_flags(tmp_path):
    from agent_lore.parsers import PARSER_VERSION
    cfg = setup_db(tmp_path); ingest(cfg); run_rules(cfg)
    con = connect(cfg)
    assert con.execute("select count(*) from flags").fetchone()[0] > 0
    con.execute("update files set parser_version = -1"); con.close()
    ingest(cfg)  # forced re-parse must clear derived flags for those sessions
    assert connect(cfg).execute("select count(*) from flags").fetchone()[0] == 0
