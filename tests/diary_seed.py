from agent_lore.db import connect


def seed(cfg, sid, turns, agent="claude_code", machine="laptop", project="proj", native=None, started=None,
         raw_path=None):
    """turns: (ts, role, text) or (ts, role, text, is_subagent); users are human unless text starts with '<'."""
    con = connect(cfg)
    con.execute("INSERT INTO sessions (sid, agent, machine, native_id, project, cwd, started_at, n_turns, raw_path) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [sid, agent, machine, native or sid, project, f"/w/{project}", started, len(turns), raw_path or sid])
    for seq, turn in enumerate(turns):
        ts, role, text, sub = (*turn, False)[:4]
        kind = None if role != "user" else ("injected" if text.startswith("<") else "human")
        con.execute("INSERT INTO turns (sid, seq, ts, role, user_kind, is_subagent, text) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [sid, seq, ts, role, kind, sub, text])
    con.close()
