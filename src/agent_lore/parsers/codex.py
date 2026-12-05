from __future__ import annotations
import json
import re
from pathlib import Path

from agent_lore.parsers.model import ParseResult, ToolCall, Turn, key_arg, tool_class

_LIMIT = 4000
_SKIP_USER = (
    "<environment_context>",
    "<user_instructions>",
    "# AGENTS.md instructions",
    "<recommended_plugins>",
    "<turn_aborted>",
)
# First kept user text decides the session. Later user turns inherit it.
_AGENT_USER = (
    "The following is the Codex agent history",
    "You are an adversarial",
    "You are reviewing",
)
_IGNORE_TOP = {
    "agent_message",
    "item_completed",
    "world_state",
    "compacted",
    "thread_settings_applied",
    "task_started",
    "task_complete",
}
_IGNORE_PAYLOAD = _IGNORE_TOP
_INNER = re.compile(r"tools\.([A-Za-z_]\w*)\(")
_CMD = re.compile(r'"cmd"\s*:\s*"((?:[^"\\]|\\.)*)"')
_PATCH = re.compile(r"\*\*\* (?:Update|Add|Delete) File: (\S+)")
# A patch quoted inside a JSON string keeps its newlines as a literal backslash-n.
_ESCAPED_BREAK = re.compile(r'(?<!\\)\\[nrt"]')
_EXIT = re.compile(r"(?i)\bexit(?:_code| code)[\"':= ]+[1-9]")

def _opt_int(value: object) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    return None

def _trim(text: str) -> str:
    return text[:_LIMIT]

def _unescape_json_string(body: str) -> str:
    try:
        return json.loads('"' + body + '"')
    except json.JSONDecodeError:
        return body

def _exec_name_and_key(outer_name: str, src: str) -> tuple[str, str | None]:
    found = _INNER.search(src)
    tool = found.group(1) if found else (outer_name or "exec")
    key: str | None = None
    if tool == "exec_command":
        match = _CMD.search(src)
        if match:
            key = _unescape_json_string(match.group(1))
    elif tool == "apply_patch":
        match = _PATCH.search(src)
        if match:
            key = match.group(1)
            cut = _ESCAPED_BREAK.search(key)
            if cut:
                key = key[:cut.start()].replace("\\\\", "\\")
    if key is not None:
        key = key[:500] or None
    return tool, key

def _join_blocks(value: object) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        if parts:
            return "\n".join(parts)
    return None

def _custom_error(text: str) -> bool:
    stripped = text.lstrip()
    if stripped.startswith("Script failed") or stripped.startswith("Script error"):
        return True
    if "Traceback (most recent call last)" in text:
        return True
    return _EXIT.search(text) is not None

def _function_output(output: object) -> tuple[str, bool]:
    """Return result text and is_error for a function_call_output payload."""
    parsed: object = output
    if isinstance(output, str):
        try:
            parsed = json.loads(output)
        except json.JSONDecodeError:
            text = output
            return text, text.lstrip().startswith("Error") or text.lstrip().startswith("error:")
    if isinstance(parsed, dict):
        meta = parsed.get("metadata") if isinstance(parsed.get("metadata"), dict) else None
        if meta is not None and "exit_code" in meta and "output" in parsed:
            out = parsed.get("output")
            text = out if isinstance(out, str) else ("" if out is None else json.dumps(out, ensure_ascii=False))
            code = _opt_int(meta.get("exit_code"))
            is_error = (code is not None and code != 0) or text.lstrip().startswith("Error") or text.lstrip().startswith("error:")
            return text, is_error
        if isinstance(output, str):
            text = output
            return text, text.lstrip().startswith("Error") or text.lstrip().startswith("error:")
        text = json.dumps(parsed, ensure_ascii=False)
        return text, False
    joined = _join_blocks(parsed)
    if joined is not None:
        return joined, joined.lstrip().startswith("Error") or joined.lstrip().startswith("error:")
    if isinstance(output, str):
        return output, output.lstrip().startswith("Error") or output.lstrip().startswith("error:")
    if output is None:
        return "", False
    text = str(output)
    return text, text.lstrip().startswith("Error") or text.lstrip().startswith("error:")

def _custom_output(output: object) -> tuple[str, bool]:
    """custom_tool_call_output. Real rollouts send a list of blocks; the spec example is a string."""
    if isinstance(output, str):
        try:
            parsed = json.loads(output)
        except json.JSONDecodeError:
            return output, _custom_error(output)
        joined = _join_blocks(parsed)
        text = joined if joined is not None else output
        return text, _custom_error(text)
    joined = _join_blocks(output)
    if joined is not None:
        return joined, _custom_error(joined)
    if output is None:
        return "", False
    text = output if isinstance(output, str) else json.dumps(output, ensure_ascii=False)
    return text, _custom_error(text)

def _message_texts(content: object) -> list[str]:
    if isinstance(content, str):
        return [content]
    if not isinstance(content, list):
        return []
    texts: list[str] = []
    for item in content:
        if isinstance(item, str):
            texts.append(item)
        elif isinstance(item, dict) and isinstance(item.get("text"), str):
            texts.append(item["text"])
    return texts

def _skip_user_text(text: str) -> bool:
    stripped = text.lstrip()
    return stripped.startswith(_SKIP_USER)

class _Session:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.session_id: str | None = None
        self.cwd: str | None = None
        self.git_branch: str | None = None
        self.model: str | None = None
        self.timestamps: list[str] = []
        self.turns: list[Turn] = []
        self.calls: list[ToolCall] = []
        self.by_id: dict[str, ToolCall] = {}
        self.bad_lines = 0
        self.call_seq = 0
        self.pending_reasoning: list[str] = []
        self.open_assistant: Turn | None = None
        self._users_are_agent: bool | None = None

    def note_ts(self, obj: dict) -> str | None:
        ts = obj.get("timestamp")
        if isinstance(ts, str) and ts:
            self.timestamps.append(ts)
            return ts
        return None

    def set_cwd(self, value: object) -> None:
        if self.cwd is None and isinstance(value, str) and value:
            self.cwd = value

    def set_branch(self, git: object) -> None:
        if self.git_branch is not None or not isinstance(git, dict):
            return
        branch = git.get("branch")
        if isinstance(branch, str) and branch:
            self.git_branch = branch

    def close_assistant(self) -> None:
        self.open_assistant = None

    def _apply_pending_reasoning(self, turn: Turn) -> None:
        if not self.pending_reasoning:
            return
        extra = "\n".join(self.pending_reasoning)
        self.pending_reasoning.clear()
        turn.reasoning = f"{turn.reasoning}\n{extra}" if turn.reasoning else extra

    def ensure_assistant(self, raw: str, ts: str | None) -> Turn:
        if self.open_assistant is None:
            turn = Turn(
                seq=len(self.turns),
                native_id=None,
                ts=ts,
                role="assistant",
                text="",
                model=self.model,
                raw_json=raw,
            )
            self._apply_pending_reasoning(turn)
            self.turns.append(turn)
            self.open_assistant = turn
        else:
            self._apply_pending_reasoning(self.open_assistant)
            if self.open_assistant.model is None:
                self.open_assistant.model = self.model
        return self.open_assistant

    def add_reasoning(self, text: str) -> None:
        if not text:
            return
        if self.open_assistant is None:
            self.pending_reasoning.append(text)
            return
        self.open_assistant.reasoning = (
            f"{self.open_assistant.reasoning}\n{text}" if self.open_assistant.reasoning else text
        )

    def _user_kind(self, text: str) -> str:
        if self._users_are_agent is None:
            self._users_are_agent = text.lstrip().startswith(_AGENT_USER)
        return "agent" if self._users_are_agent else "human"

    def add_turn(self, role: str, text: str, raw: str, ts: str | None) -> Turn:
        self.close_assistant()
        turn = Turn(
            seq=len(self.turns),
            native_id=None,
            ts=ts,
            role=role,
            text=text,
            model=self.model if role == "assistant" else None,
            raw_json=raw,
            user_kind=self._user_kind(text) if role == "user" else None,
        )
        self.turns.append(turn)
        return turn

    def append_assistant_text(self, text: str, raw: str, ts: str | None) -> None:
        turn = self.ensure_assistant(raw, ts)
        if text:
            turn.text = f"{turn.text}\n{text}" if turn.text else text
        if turn.model is None:
            turn.model = self.model

    def add_call(self, call_id: str, name: str, key: str | None, input_json: str, raw: str, ts: str | None) -> ToolCall:
        turn = self.ensure_assistant(raw, ts)
        cid = call_id or f"missing-{self.call_seq}"
        if cid in self.by_id:
            cid = f"{cid}~{self.call_seq}"
        call = ToolCall(
            call_id=cid,
            turn_seq=turn.seq,
            seq=self.call_seq,
            tool_name=name,
            tool_class=tool_class(name),
            key_arg=key,
            input_json=input_json,
        )
        self.call_seq += 1
        self.calls.append(call)
        self.by_id[cid] = call
        return call

    def attach_output(self, call_id: object, text: str, is_error: bool) -> None:
        if not isinstance(call_id, str):
            return
        call = self.by_id.get(call_id)
        if call is None:
            return
        trimmed = _trim(text)
        call.result_text = trimmed
        call.is_error = is_error
        if is_error:
            call.error_text = trimmed

    def apply_usage(self, info: object) -> None:
        if not isinstance(info, dict):
            return
        usage = info.get("last_token_usage")
        if not isinstance(usage, dict):
            return
        turn = self.open_assistant
        if turn is None:
            for candidate in reversed(self.turns):
                if candidate.role == "assistant":
                    turn = candidate
                    break
        if turn is None:
            return
        turn.tokens_in = _opt_int(usage.get("input_tokens"))
        turn.tokens_out = _opt_int(usage.get("output_tokens"))
        turn.tokens_cache = _opt_int(usage.get("cached_input_tokens"))

    def result(self) -> ParseResult:
        return ParseResult(
            session_id=self.session_id or self.path.stem,
            agent="codex",
            cwd=self.cwd,
            git_branch=self.git_branch,
            started_at=min(self.timestamps) if self.timestamps else None,
            ended_at=max(self.timestamps) if self.timestamps else None,
            turns=self.turns,
            tool_calls=self.calls,
            bad_lines=self.bad_lines,
        )

def _on_message(sess: _Session, payload: dict, raw: str, ts: str | None) -> None:
    role = payload.get("role") if isinstance(payload.get("role"), str) else "user"
    texts = _message_texts(payload.get("content"))
    if role == "user":
        texts = [text for text in texts if not _skip_user_text(text)]
        if not texts:
            return
    if role == "assistant":
        sess.append_assistant_text("\n".join(texts), raw, ts)
        return
    sess.add_turn(role, "\n".join(texts), raw, ts)

def _on_reasoning(sess: _Session, payload: dict) -> None:
    summary = payload.get("summary")
    parts: list[str] = []
    if isinstance(summary, list):
        for item in summary:
            if isinstance(item, dict) and isinstance(item.get("text"), str) and item["text"]:
                parts.append(item["text"])
    if parts:
        sess.add_reasoning("\n".join(parts))

def _on_function_call(sess: _Session, payload: dict, raw: str, ts: str | None) -> None:
    name = payload.get("name") if isinstance(payload.get("name"), str) else ""
    arguments = payload.get("arguments")
    input_json = arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False)
    parsed: object = None
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except json.JSONDecodeError:
            parsed = None
    elif isinstance(arguments, dict):
        parsed = arguments
    key: str | None = None
    if isinstance(parsed, dict):
        task = parsed.get("task_name")
        if isinstance(task, str) and task:
            key = task[:500]
        else:
            key = key_arg(name, parsed)
    call_id = payload.get("call_id") if isinstance(payload.get("call_id"), str) else ""
    sess.add_call(call_id, name, key, input_json, raw, ts)

def _on_custom_call(sess: _Session, payload: dict, raw: str, ts: str | None) -> None:
    outer = payload.get("name") if isinstance(payload.get("name"), str) else "exec"
    src = payload.get("input")
    src_text = src if isinstance(src, str) else json.dumps(src, ensure_ascii=False)
    name, key = _exec_name_and_key(outer, src_text)
    call_id = payload.get("call_id") if isinstance(payload.get("call_id"), str) else ""
    sess.add_call(call_id, name, key, src_text, raw, ts)

def _handle(sess: _Session, obj: dict, raw: str) -> None:
    ts = sess.note_ts(obj)
    kind = obj.get("type")
    if kind in _IGNORE_TOP:
        return
    payload = obj.get("payload")
    if not isinstance(payload, dict):
        return
    ptype = payload.get("type")
    if kind == "session_meta":
        if sess.session_id is None and isinstance(payload.get("id"), str) and payload.get("id"):
            sess.session_id = payload["id"]
        sess.set_cwd(payload.get("cwd"))
        sess.set_branch(payload.get("git"))
        return
    if kind == "turn_context":
        sess.set_cwd(payload.get("cwd"))
        model = payload.get("model")
        if isinstance(model, str) and model:
            sess.model = model
        return
    if kind == "event_msg":
        if ptype == "token_count":
            sess.apply_usage(payload.get("info"))
        return
    if kind != "response_item":
        return
    if ptype in _IGNORE_PAYLOAD or ptype is None:
        return
    if ptype == "message":
        _on_message(sess, payload, raw, ts)
    elif ptype == "reasoning":
        _on_reasoning(sess, payload)
    elif ptype == "function_call":
        _on_function_call(sess, payload, raw, ts)
    elif ptype == "custom_tool_call":
        _on_custom_call(sess, payload, raw, ts)
    elif ptype == "function_call_output":
        text, is_error = _function_output(payload.get("output"))
        sess.attach_output(payload.get("call_id"), text, is_error)
    elif ptype == "custom_tool_call_output":
        text, is_error = _custom_output(payload.get("output"))
        sess.attach_output(payload.get("call_id"), text, is_error)

def parse_codex(path: Path) -> ParseResult:
    sess = _Session(path)
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            raw = line.rstrip("\r\n")
            if not raw.strip():
                continue
            try:
                obj = json.loads(raw)
                if not isinstance(obj, dict):
                    sess.bad_lines += 1
                    continue
                _handle(sess, obj, raw)
            except Exception:
                sess.bad_lines += 1
    return sess.result()
