from agent_lore.sources import SOURCES, discover

def _src(agent):
    return next(src for src in SOURCES if src.agent == agent)

def _touch(home, rel):
    path = home / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    return path

def _rels(agent, home):
    return {rel.as_posix() for _path, rel in discover(_src(agent), home=home)}

def test_windows_roots_match_darwin():
    for agent in ("gemini", "grok", "kiro", "cursor"):
        src = _src(agent)
        assert src.roots["win32"] == src.roots["darwin"] == src.roots["linux"]
        assert all(path.startswith("~/.") for path in src.roots["win32"])

def test_gemini_keeps_transcripts_and_conversation_dbs(tmp_path):
    home = tmp_path / "home"
    keep = [
        ".gemini/antigravity-cli/brain/abc/.system_generated/logs/transcript.jsonl",
        ".gemini/antigravity-cli/brain/abc/.system_generated/logs/transcript_full.jsonl",
        ".gemini/antigravity-cli/history.jsonl",
        ".gemini/antigravity-cli/conversations/abc.db",
        ".gemini/antigravity-cli/conversations/abc.db-wal",
        ".gemini/antigravity-cli/conversations/abc.db-shm",
        ".gemini/antigravity-cli/conversation_summaries.db",
        ".gemini/antigravity-cli/conversation_summaries.db-wal",
        ".gemini/antigravity-cli/conversation_summaries.db-shm",
    ]
    skip = [
        ".gemini/antigravity-cli/brain/abc/.system_generated/logs/chunks/transcript/00000000.jsonl",
        ".gemini/antigravity-cli/brain/abc/.system_generated/logs/chunks/transcript_full/00000000.jsonl",
        ".gemini/tmp/scratchpad/session.jsonl",
        ".gemini/history/scratchpad/.project_root",
        ".gemini/antigravity-cli/antigravity-oauth-token",
        ".gemini/antigravity-cli/bin/agentapi",
        ".gemini/antigravity-cli/log/cli.log",
        ".gemini/antigravity-cli/builtin/skills/plugin/SKILL.md",
        ".gemini/antigravity-cli/cache/last_conversations.json",
        ".gemini/antigravity-cli/brain/abc/.tempmediaStorage/media.png",
        ".gemini/antigravity-cli/brain/abc/.system_generated/logs/transcript.jsonl.lock",
    ]
    for rel in keep + skip:
        _touch(home, rel)
    found = _rels("gemini", home)
    assert found == {
        "brain/abc/.system_generated/logs/transcript.jsonl",
        "brain/abc/.system_generated/logs/transcript_full.jsonl",
        "history.jsonl",
        "conversations/abc.db",
        "conversations/abc.db-wal",
        "conversations/abc.db-shm",
        "conversation_summaries.db",
        "conversation_summaries.db-wal",
        "conversation_summaries.db-shm",
    }

def test_grok_keeps_session_text_and_skips_caches(tmp_path):
    home = tmp_path / "home"
    cwd = ".grok/sessions/%2FUsers%2Fme%2FDev%2Fapp/00000000-0000-4000-8000-000000000001"
    keep = [
        f"{cwd}/chat_history.jsonl",
        f"{cwd}/updates.jsonl",
        f"{cwd}/summary.json",
        f"{cwd}/system_prompt.txt",
        f"{cwd}/terminal/call-1.log",
        f"{cwd}/prompts/prompt_0.txt",
        f"{cwd}/recap_requests/aa.json",
        ".grok/sessions/%2FUsers%2Fme%2FDev%2Fapp/prompt_history.jsonl",
        ".grok/active_sessions.json",
    ]
    skip = [
        f"{cwd}/downloads/1.pdf",
        f"{cwd}/downloads/note.txt",
        f"{cwd}/web_fetch/1.txt",
        f"{cwd}/web_fetch/1.md",
        f"{cwd}/chat_history.jsonl.lock",
        ".grok/marketplace-cache/plugin.json",
        ".grok/downloads/extra.json",
        ".grok/auth.json",
        ".grok/sessions/session_search.sqlite",
        ".grok/memtrace/1700000000-1000.jsonl",
        ".grok/logs/unified.jsonl",
    ]
    for rel in keep + skip:
        _touch(home, rel)
    found = _rels("grok", home)
    assert found == {
        "sessions/%2FUsers%2Fme%2FDev%2Fapp/00000000-0000-4000-8000-000000000001/chat_history.jsonl",
        "sessions/%2FUsers%2Fme%2FDev%2Fapp/00000000-0000-4000-8000-000000000001/updates.jsonl",
        "sessions/%2FUsers%2Fme%2FDev%2Fapp/00000000-0000-4000-8000-000000000001/summary.json",
        "sessions/%2FUsers%2Fme%2FDev%2Fapp/00000000-0000-4000-8000-000000000001/system_prompt.txt",
        "sessions/%2FUsers%2Fme%2FDev%2Fapp/00000000-0000-4000-8000-000000000001/terminal/call-1.log",
        "sessions/%2FUsers%2Fme%2FDev%2Fapp/00000000-0000-4000-8000-000000000001/prompts/prompt_0.txt",
        "sessions/%2FUsers%2Fme%2FDev%2Fapp/00000000-0000-4000-8000-000000000001/recap_requests/aa.json",
        "sessions/%2FUsers%2Fme%2FDev%2Fapp/prompt_history.jsonl",
        "active_sessions.json",
    }

def test_kiro_keeps_session_json_and_skips_crew(tmp_path):
    home = tmp_path / "home"
    keep = [
        ".kiro/sessions/cli/00000000-0000-4000-8000-000000000002.json",
        ".kiro/sessions/cli/00000000-0000-4000-8000-000000000002.jsonl",
        ".kiro/sessions/aaaa1111bbbb2222/sess_11111111/session.json",
        ".kiro/sessions/aaaa1111bbbb2222/sess_11111111/messages.jsonl",
        ".kiro/session-index/aaaa1111bbbb2222.jsonl",
    ]
    skip = [
        ".kiro/sessions/cli/00000000-0000-4000-8000-000000000002.lock",
        ".kiro/sessions/cli/00000000-0000-4000-8000-000000000002.history",
        ".kiro/sessions/aaaa1111bbbb2222/sess_11111111/publish.cursor",
        ".kiro/crew/sessions/chat.jsonl",
        ".kiro/crew/sessions/chat.json",
        ".kiro/crew/security_events.jsonl",
        ".kiro/crew/models/embed.gguf",
        ".kiro/extensions/ms-python/package.json",
        ".kiro/session-index/.migration-v3",
        ".kiro/logs/kiro.log",
    ]
    for rel in keep + skip:
        _touch(home, rel)
    found = _rels("kiro", home)
    assert found == {
        "sessions/cli/00000000-0000-4000-8000-000000000002.json",
        "sessions/cli/00000000-0000-4000-8000-000000000002.jsonl",
        "sessions/aaaa1111bbbb2222/sess_11111111/session.json",
        "sessions/aaaa1111bbbb2222/sess_11111111/messages.jsonl",
        "session-index/aaaa1111bbbb2222.jsonl",
    }

def test_cursor_keeps_db_siblings_and_transcripts(tmp_path):
    home = tmp_path / "home"
    keep = [
        ".cursor/chats/proj/sid/store.db",
        ".cursor/chats/proj/sid/store.db-wal",
        ".cursor/chats/proj/sid/store.db-shm",
        ".cursor/chats/proj/sid/meta.json",
        ".cursor/chats/proj/sid/prompt_history.json",
        ".cursor/projects/Users-me-Dev/agent-transcripts/sid/sid.jsonl",
    ]
    skip = [
        ".cursor/extensions/publisher/store.db",
        ".cursor/plugins/publisher/chat.json",
        ".cursor/projects/Users-me-Dev/terminals/1.txt",
        ".cursor/projects/Users-me-Dev/agent-tools/out.txt",
        ".cursor/projects/Users-me-Dev/worker.log",
        ".cursor/projects/Users-me-Dev/examplees/node_modules/cursor/example/dag-layout.d.ts",
        ".cursor/projects/Users-me-Dev/mcp-auth.json",
        ".cursor/ai-tracking/ai-code-tracking.db",
        ".cursor/chats/proj/sid/store.db.lock",
    ]
    for rel in keep + skip:
        _touch(home, rel)
    found = _rels("cursor", home)
    assert found == {
        "chats/proj/sid/store.db",
        "chats/proj/sid/store.db-wal",
        "chats/proj/sid/store.db-shm",
        "chats/proj/sid/meta.json",
        "chats/proj/sid/prompt_history.json",
        "projects/Users-me-Dev/agent-transcripts/sid/sid.jsonl",
    }


def _ide(agent):
    return next(src for src in SOURCES if src.agent == agent and src.subdir == "ide")


def test_gemini_ide_folders_are_prefixed_and_skip_media(tmp_path):
    home = tmp_path / "home"
    src = next(s for s in SOURCES if s.agent == "gemini" and len(s.roots["win32"]) == 3)
    keep = [
        ".gemini/antigravity-ide/brain/abc/.system_generated/logs/transcript_full.jsonl",
        ".gemini/antigravity-ide/brain/abc/.system_generated/messages/m1.json",
        ".gemini/antigravity-ide/brain/abc/task.md",
        ".gemini/antigravity-ide/brain/abc/task.md.resolved.0",
        ".gemini/antigravity/conversations/abc.pb",
        ".gemini/antigravity-backup/annotations/abc.pbtxt",
    ]
    skip = [
        ".gemini/antigravity-ide/browser_recordings/abc/frame.jpg",
        ".gemini/antigravity-ide/brain/abc/shot.png",
        ".gemini/antigravity-ide/brain/abc/.system_generated/click_feedback/c.png",
        ".gemini/antigravity-ide/builtin/skills/x/doc.md",
        ".gemini/antigravity-ide/mcp/example-api/tool.json",
    ]
    for rel in keep + skip:
        _touch(home, rel)
    found = {rel.as_posix() for _path, rel in discover(src, home=home)}
    assert found == {rel.removeprefix(".gemini/") for rel in keep}


def test_kiro_snapshots_are_not_conversation(tmp_path):
    home = tmp_path / "home"
    _touch(home, ".kiro/sessions/aaaa1111bbbb2222/sess_11111111/messages.jsonl")
    _touch(home, ".kiro/sessions/aaaa1111bbbb2222/sess_11111111/snapshots/00000001/powers/x/power.json")
    assert _rels("kiro", home) == {"sessions/aaaa1111bbbb2222/sess_11111111/messages.jsonl"}


def test_editor_stores_use_os_app_data(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setattr("agent_lore.sources.sys.platform", "win32")
    app = "AppData/Roaming"
    keep_cursor = [
        f"{app}/Cursor/User/globalStorage/state.vscdb",
        f"{app}/Cursor/User/globalStorage/state.vscdb-wal",
        f"{app}/Cursor/User/workspaceStorage/ws01/state.vscdb",
        f"{app}/Cursor/User/workspaceStorage/ws01/workspace.json",
    ]
    skip_cursor = [
        f"{app}/Cursor/User/globalStorage/state.vscdb.backup",
        f"{app}/Cursor/User/globalStorage/anysphere.cursor-retrieval/x.js",
        f"{app}/Cursor/User/workspaceStorage/ws01/anysphere.cursor-retrieval/x.txt",
    ]
    keep_kiro = [
        f"{app}/Kiro/User/globalStorage/kiro.kiroagent/ws02/chat01.chat",
        f"{app}/Kiro/User/globalStorage/kiro.kiroagent/ws02/ws03/chat02",
        f"{app}/Kiro/User/globalStorage/kiro.kiroagent/workspace-sessions/ZDpc/chat03.json",
    ]
    skip_kiro = [
        f"{app}/Kiro/User/globalStorage/kiro.kiroagent/index/lancedb/x.lance",
        f"{app}/Kiro/User/globalStorage/kiro.kiroagent/dev_data/devdata.sqlite",
    ]
    for rel in keep_cursor + skip_cursor + keep_kiro + skip_kiro:
        _touch(home, rel)
    cursor = {rel.as_posix() for src in SOURCES if src.agent == "cursor" and src.subdir == "ide"
              for _path, rel in discover(src, home=home)}
    assert cursor == {
        "ide/globalStorage/state.vscdb",
        "ide/workspaceStorage/ws01/state.vscdb",
        "ide/workspaceStorage/ws01/workspace.json",
    }
    kiro = {rel.as_posix() for _path, rel in discover(_ide("kiro"), home=home)}
    assert kiro == {"ide/ws02/chat01.chat", "ide/ws02/ws03/chat02", "ide/workspace-sessions/ZDpc/chat03.json"}


def test_ide_paths_never_collide_with_cli_paths():
    for agent in ("cursor", "kiro"):
        assert _ide(agent).subdir == "ide"
        assert all(not inc.startswith("ide/") for src in SOURCES if src.agent == agent and not src.subdir for inc in src.include)


def test_opencode_is_a_snapshot_source_that_drops_credential_tables(tmp_path):
    src = _src("opencode")
    assert src.snapshot is True
    assert {"account", "account_state", "control_account", "credential", "session_share",
            "permission", "event", "event_sequence"} <= set(src.drop_tables)
    home = tmp_path / "home"
    for rel in (".local/share/opencode/opencode.db", ".local/share/opencode/opencode.db-wal",
                ".local/share/opencode/opencode.db-shm", ".local/share/opencode/auth.json",
                ".local/share/opencode/log/x.log"):
        _touch(home, rel)
    assert _rels("opencode", home) == {"opencode.db"}   # auth.json is never collected; -wal is read via backup

def test_live_databases_with_secrets_are_snapshots_that_drop_them():
    assert [(s.agent, s.drop_tables[0]) for s in SOURCES if s.drop_tables and s.agent == "cursor"] == [("cursor", "ItemTable")]
    assert [s.agent for s in SOURCES if s.drop_tables] == ["opencode", "cursor"]
    # Every other database that holds sign-ins beside its chats lists what to keep instead.
    assert all(s.keep_tables for s in SOURCES if s.snapshot and s.agent not in ("opencode", "cursor", "cursor_sdk"))  # sdk: chats only
