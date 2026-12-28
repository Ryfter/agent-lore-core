from __future__ import annotations
from dataclasses import dataclass

@dataclass
class ToolCall:
    call_id: str
    turn_seq: int
    seq: int
    tool_name: str
    tool_class: str
    key_arg: str | None
    input_json: str
    result_text: str | None = None
    is_error: bool = False
    error_text: str | None = None

@dataclass
class Turn:
    seq: int
    native_id: str | None
    ts: str | None
    role: str
    text: str
    reasoning: str | None = None
    is_subagent: bool = False
    user_kind: str | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None
    tokens_cache: int | None = None
    model: str | None = None
    raw_json: str = ""

@dataclass
class ParseResult:
    session_id: str
    agent: str
    cwd: str | None
    git_branch: str | None
    started_at: str | None
    ended_at: str | None
    turns: list[Turn]
    tool_calls: list[ToolCall]
    bad_lines: int = 0

_CLASS = {
    "read": {"Read", "NotebookRead", "read_file", "view", "view_file", "read", "ReadFile", "read_file_v2", "read_files", "view_image"},
    "edit": {
        "Edit", "Write", "MultiEdit", "NotebookEdit", "apply_patch", "write_file", "edit_file",
        "search_replace", "write", "write_to_file", "StrReplace", "ApplyPatch", "Delete",
        "fs_write", "str_replace", "replace_file_content", "multi_replace_file_content", "delete_file", "edit_file_v2",
        "edit", "patch", "multiedit",  # OpenCode (lowercase)
        "create", "str_replace_editor",  # Copilot
    },
    "shell": {
        "Bash", "bash", "shell", "exec_command", "PowerShell", "local_shell", "write_stdin",
        "run_terminal_command", "run_command", "Shell", "AwaitShell", "execute_pwsh", "execute_bash", "shell_command",
        "run_terminal_command_v2", "run_terminal_cmd",
        "shell_output", "kill_shell",  # Command Code
        "powershell", "read_powershell", "write_powershell", "stop_powershell",  # Copilot on Windows
        "read_bash", "write_bash", "stop_bash",  # Copilot
    },
    "search": {
        "Grep", "Glob", "LS", "search", "find", "list_dir", "grep", "grep_search", "find_by_name", "rg",
        "list_directory", "ripgrep_raw_search", "glob_file_search", "file_search",
        "glob", "list",  # OpenCode
        "read_directory",  # Command Code
    },
    "web": {"WebFetch", "WebSearch", "web_search", "web__run", "web_fetch", "search_web", "remote_web_search", "read_url_content", "webfetch", "websearch", "fetch_url"},
    "subagent": {
        "Agent", "Task", "spawn_agent", "spawn_subagent", "SendMessage", "send_message", "wait_agent",
        "list_agents", "ListAgents", "followup_task", "invoke_subagent", "invoke_sub_agent", "subagent_response",
        "get_command_or_subagent_output", "task",
        "agent", "agent_output",  # Command Code
    },
    "mcp": {
        "CallMcpTool", "GetMcpTools", "CallDynamicTool", "GetDynamicTools", "use_tool", "search_tool", "ToolSearch",
        "get_mcp_tools",
    },
    "plan": {
        "TodoWrite", "todo_write", "update_plan", "todo_list", "manage_task", "update_current_step",
        "TaskCreate", "TaskUpdate", "todowrite", "todoread",
        "task_create", "task_update",  # Command Code
    },
    "ask": {"AskUserQuestion", "ask_user_question", "AskQuestion", "ask_question", "question"},
}

def tool_class(name: str) -> str:
    # Claude Code `mcp__server__tool`; the Cursor editor `mcp_server_tool` and `mcp-server-tool`.
    if name.startswith(("mcp__", "mcp_", "mcp-")):
        return "mcp"
    return next((c for c, names in _CLASS.items() if name in names), "other")

_KEYS = (
    "file_path",
    "filePath",
    "path",
    "notebook_path",
    "command",
    "cmd",
    "pattern",
    "url",
    "query",
    "description",
    "target_file",
    "target_directory",
    "AbsolutePath",
    "Pattern",
    "SearchDirectory",
    "CommandLine",
    "SearchPath",
    "TargetFile",
    "Query",
    "Cwd",
)

def key_arg(name: str, inp: dict) -> str | None:
    for k in _KEYS:
        v = inp.get(k) if isinstance(inp, dict) else None
        if v:
            return (" ".join(v) if isinstance(v, list) else str(v))[:500]
    return None
