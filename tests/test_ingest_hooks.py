import json
from pathlib import Path

from agent_lore.collect import collect
from agent_lore.config import Config
from agent_lore.db import connect
from agent_lore.ingest import ingest
from agent_lore.parsers import COMPANIONS, NATIVE_ID, PARSER_VERSION, PARSERS, SESSION_FILE
from agent_lore.parsers.model import ParseResult, Turn
from agent_lore.sources import SourceDef

FX = Path(__file__).parent / "fixtures"


def _roots(path: str) -> dict[str, list[str]]:
    return {platform: [path] for platform in ("darwin", "linux", "win32")}


def _parse_probe(path: Path) -> ParseResult:
    side = path.with_name("extra.json")
    cwd = json.loads(side.read_text())["cwd"] if side.is_file() else None
    text = ""
    for line in path.read_text().splitlines():
        if line.strip():
            text = json.loads(line)["text"]
    return ParseResult(
        session_id=path.parent.name,
        agent="probe",
        cwd=cwd,
        git_branch=None,
        started_at=None,
        ended_at=None,
        turns=[Turn(seq=0, native_id=None, ts=None, role="user", text=text, user_kind="human", raw_json=line)],
        tool_calls=[],
    )


def test_hooks_keep_entry_files_and_reparse_companions(tmp_path):
    """Only session entry files ingest. A companion change re-parses. Claude and Codex still skip."""
    home = tmp_path / "home"
    entry_dir = home / "probe/sessions/sess-1"
    entry_dir.mkdir(parents=True)
    (entry_dir / "session.jsonl").write_text('{"text":"hello"}\n')
    (entry_dir / "extra.json").write_text('{"cwd":"/Users/dev/proj/alpha"}\n')
    (entry_dir / "notes.txt").write_text("not a session\n")
    (home / "probe/terminal").mkdir()
    (home / "probe/terminal/call1.log").write_text("log\n")
    claude = home / ".claude/projects/-Users-user-Dev-ProjectA"
    claude.mkdir(parents=True)
    (claude / "S1.jsonl").write_text((FX / "claude_code/basic.jsonl").read_text())
    codex = home / ".codex/sessions"
    codex.mkdir(parents=True)
    (codex / "C1.jsonl").write_text((FX / "codex/basic.jsonl").read_text())

    saved = (
        dict(PARSERS),
        dict(PARSER_VERSION),
        dict(SESSION_FILE),
        dict(NATIVE_ID),
        dict(COMPANIONS),
    )
    PARSERS["probe"] = _parse_probe
    PARSER_VERSION["probe"] = 1
    SESSION_FILE["probe"] = lambda path: path.name == "session.jsonl"
    NATIVE_ID["probe"] = lambda path: path.parent.name
    COMPANIONS["probe"] = lambda path: [path.with_name("extra.json")]
    try:
        cfg = Config(machine="laptop", data_dir=tmp_path / "data", dev_roots=["/Users/user/Dev"])
        collect(
            cfg,
            [
                SourceDef("probe", _roots("~/probe"), ["**/*"]),
                SourceDef("claude_code", _roots("~/.claude/projects"), ["**/*.jsonl"]),
                SourceDef("codex", _roots("~/.codex/sessions"), ["**/*.jsonl"]),
            ],
            home=home,
        )
        first = ingest(cfg)
        second = ingest(cfg)
        assert first["sessions"] == 3 and first["errors"] == 0
        assert second["skipped"] == 3 and second["sessions"] == 0
        con = connect(cfg)
        assert con.execute("select sid, cwd from sessions where agent = 'probe'").fetchone() == (
            "probe:laptop:sess-1",
            "/Users/dev/proj/alpha",
        )
        assert con.execute("select count(*) from sessions").fetchone()[0] == 3
        # Ingest hashes the collected copy that sits beside the entry file.
        collected = Path(con.execute("select raw_path from sessions where agent = 'probe'").fetchone()[0])
        collected.with_name("extra.json").write_text('{"cwd":"/Users/dev/proj/beta"}\n')
        third = ingest(cfg)
        assert third["sessions"] == 1 and third["skipped"] == 2
        assert connect(cfg).execute("select cwd from sessions where agent = 'probe'").fetchone()[0] == (
            "/Users/dev/proj/beta"
        )
    finally:
        PARSERS.clear()
        PARSERS.update(saved[0])
        PARSER_VERSION.clear()
        PARSER_VERSION.update(saved[1])
        SESSION_FILE.clear()
        SESSION_FILE.update(saved[2])
        NATIVE_ID.clear()
        NATIVE_ID.update(saved[3])
        COMPANIONS.clear()
        COMPANIONS.update(saved[4])


def test_missing_non_entry_is_not_an_ingest_error(tmp_path):
    """A missing sidecar is not an error. A missing entry is, including a Kiro file that is gone."""
    home = tmp_path / "home"
    entry = home / "probe/sessions/sess-1"
    entry.mkdir(parents=True)
    (entry / "session.jsonl").write_text('{"text":"hello"}\n')
    (entry / "extra.json").write_text('{"cwd":"/Users/dev/proj/alpha"}\n')
    (entry / "notes.txt").write_text("not a session\n")
    kiro = home / ".kiro/sessions/cli"
    kiro.mkdir(parents=True)
    (kiro / "full.jsonl").write_text("{}\n")
    (kiro / "full.json").write_text("{}\n")
    (kiro / "empty.jsonl").write_bytes(b"")
    index = home / ".kiro/session-index"
    index.mkdir(parents=True)
    (index / "index.jsonl").write_text("{}\n")

    saved = (
        dict(PARSERS),
        dict(PARSER_VERSION),
        dict(SESSION_FILE),
        dict(NATIVE_ID),
        dict(COMPANIONS),
    )
    PARSERS["probe"] = _parse_probe
    PARSER_VERSION["probe"] = 1
    SESSION_FILE["probe"] = lambda path: path.name == "session.jsonl"
    NATIVE_ID["probe"] = lambda path: path.parent.name
    COMPANIONS["probe"] = lambda path: [path.with_name("extra.json")]
    try:
        cfg = Config(machine="laptop", data_dir=tmp_path / "data", dev_roots=["/Users/user/Dev"])
        collect(
            cfg,
            [
                SourceDef("probe", _roots("~/probe"), ["**/*"]),
                SourceDef(
                    "kiro",
                    _roots("~/.kiro"),
                    ["sessions/**/*.json", "sessions/**/*.jsonl", "session-index/**/*.jsonl"],
                ),
            ],
            home=home,
        )
        raw = cfg.data_dir / "raw" / "laptop"
        for rel in (
            "probe/sessions/sess-1/extra.json",
            "probe/sessions/sess-1/notes.txt",
            "kiro/sessions/cli/full.jsonl",
            "kiro/sessions/cli/full.json",
            "kiro/sessions/cli/empty.jsonl",
            "kiro/session-index/index.jsonl",
        ):
            (raw / rel).unlink()
        first = ingest(cfg)
        assert first["errors"] == 1
        assert first["sessions"] == 1
        (raw / "probe/sessions/sess-1/extra.json").write_text('{"cwd":"/Users/dev/proj/beta"}\n')
        second = ingest(cfg)
        assert second["errors"] == 1 and second["sessions"] == 1
        assert connect(cfg).execute("select cwd from sessions where agent = 'probe'").fetchone()[0] == (
            "/Users/dev/proj/beta"
        )
    finally:
        PARSERS.clear()
        PARSERS.update(saved[0])
        PARSER_VERSION.clear()
        PARSER_VERSION.update(saved[1])
        SESSION_FILE.clear()
        SESSION_FILE.update(saved[2])
        NATIVE_ID.clear()
        NATIVE_ID.update(saved[3])
        COMPANIONS.clear()
        COMPANIONS.update(saved[4])
