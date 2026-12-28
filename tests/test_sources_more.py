"""Tools found by the coverage audit: their chats are backed up, even where no parser reads them yet."""
from agent_lore.collect import collect
from agent_lore.config import Config
from agent_lore.ingest import ingest
from agent_lore.sources import SOURCES

KEPT = {
    "commandcode": [".commandcode/projects/users-x-dev-app/a.jsonl", ".commandcode/history.jsonl"],
    "copilot": [".copilot/session-state/1234/events.jsonl", ".copilot/history-session-state/session_1.json"],
    "muse": [".local/share/muse/sessions/2026/12/22/abc/session.jsonl"],
    "pi": [".pi/agent/sessions/--Users-x--/2026.jsonl"],
    "claude_code": [".claude-infinitary-0000/projects/p/s.jsonl", ".claude/projects/p/t.jsonl"],
}
LEFT = [
    ".commandcode/projects/private-var-folders-xx-t-trial/b.jsonl",  # throwaway test runs
    ".commandcode/projects/c-users-x-appdata-local-temp-run/c.jsonl",
    ".commandcode/auth.json",
    ".copilot/config.json",
    ".pi/agent/auth.json",
    ".local/share/muse/auth.json",
    ".claude-infinitary-0000/.credentials.json",
]


def test_audited_tools_are_backed_up_and_nothing_else(tmp_path):
    home = tmp_path / "home"
    for rel in [p for paths in KEPT.values() for p in paths] + LEFT:
        path = home / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"type":"note"}\n', encoding="utf-8")
    cfg = Config(machine="host", data_dir=tmp_path / "data", dev_roots=[])

    result = collect(cfg, SOURCES, home=home)

    assert not result.errors and result.copied == sum(len(v) for v in KEPT.values())
    raw = cfg.data_dir / "raw" / "host"
    for agent, paths in KEPT.items():
        names = {p.name for p in (raw / agent).rglob("*") if p.is_file()}
        assert names == {p.rsplit("/", 1)[1] for p in paths}, agent
    assert ingest(cfg)["errors"] == 0
    assert collect(cfg, SOURCES, home=home).copied == 0
