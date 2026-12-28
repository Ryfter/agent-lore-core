"""Readers for the smaller stores: apps and tools whose formats are simple enough to share one file.

Perplexity Computer, Copilot CLI, Pi, LM Studio and the Grok agent daemon keep one chat per file. kiro-cli,
AnythingLLM, Unsloth Studio and Omi keep every chat in one database, so those return a list. Databases are read
from the collected snapshot, opened read-only.
"""
from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

from agent_lore.parsers.claude_code import _INJECTED_PREFIXES, _opt_int, _trim
from agent_lore.parsers.cursor import _classify_user, _ms
from agent_lore.parsers.model import ParseResult, ToolCall, Turn, key_arg, tool_class


def _dict(value: object) -> dict:
    return value if isinstance(value, dict) else {}


def _json(value: object) -> object:
    if isinstance(value, (str, bytes)):
        try:
            return json.loads(value)
        except ValueError:
            return None
    return value


def _when(value: object) -> str | None:
    """A timestamp as given (ISO text) or from epoch milliseconds."""
    return value if isinstance(value, str) else _ms(value)


def _texts(content: object, kind: str = "text", key: str = "text", joined: str = "\n") -> str:
    if isinstance(content, str):
        return content if kind == "text" else ""
    return joined.join(b[key] for b in content or [] if isinstance(b, dict) and b.get("type") == kind
                       and isinstance(b.get(key), str)) if isinstance(content, list) else ""


class _Chat:
    """Turns and tool calls of one session, in the order they are added."""

    def __init__(self, agent: str, session_id: str):
        self.agent, self.session_id = agent, session_id
        self.cwd: str | None = None
        self.branch: str | None = None
        self.turns: list[Turn] = []
        self.calls: list[ToolCall] = []
        self.by_id: dict[str, ToolCall] = {}
        self.stamps: list[str] = []
        self.bad_lines = 0

    def turn(self, role: str, text: str, ts: str | None = None, raw: object = "", **extra) -> Turn:
        if role == "user" and "user_kind" not in extra:
            extra["user_kind"] = "injected" if text.lstrip().startswith(_INJECTED_PREFIXES) else "human"
        if ts:
            self.stamps.append(ts)
        raw = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)
        made = Turn(seq=len(self.turns), native_id=None, ts=ts, role=role, text=_trim(text), raw_json=_trim(raw),
                    **extra)
        self.turns.append(made)
        return made

    def call(self, call_id: object, name: object, inp: object, turn: Turn | None = None) -> ToolCall:
        name = str(name or "")
        args = _dict(_json(inp))
        if turn is None:
            turn = self.turns[-1] if self.turns and self.turns[-1].role == "assistant" else self.turn("assistant", "")
        made = ToolCall(
            call_id=str(call_id or f"missing-{len(self.calls)}"), turn_seq=turn.seq, seq=len(self.calls),
            tool_name=name, tool_class=tool_class(name), key_arg=key_arg(name, args),
            input_json=json.dumps(args, ensure_ascii=False),
        )
        self.calls.append(made)
        self.by_id[made.call_id] = made
        return made

    def answer(self, call_id: object, text: str, failed: bool) -> None:
        call = self.by_id.get(str(call_id))
        if call is None:
            return
        call.result_text = _trim(text)
        if failed:
            call.is_error = True
            call.error_text = call.result_text

    def done(self) -> ParseResult:
        return ParseResult(
            session_id=self.session_id, agent=self.agent, cwd=self.cwd, git_branch=self.branch,
            started_at=min(self.stamps) if self.stamps else None, ended_at=max(self.stamps) if self.stamps else None,
            turns=self.turns, tool_calls=self.calls, bad_lines=self.bad_lines,
        )


def _records(path: Path, chat: _Chat) -> Iterator[dict]:
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.strip():
                continue
            found = _json(line)
            if isinstance(found, dict):
                yield found
            else:
                chat.bad_lines += 1


def parse_perplexity(path: Path) -> ParseResult:
    chat = _Chat("perplexity", path.stem)
    items: dict[str, tuple[str | None, dict, list]] = {}  # a step is written again as it progresses
    for record in _records(path, chat):
        if record.get("type") == "session":
            chat.cwd = record.get("folder") or chat.cwd
            continue
        item = _dict(record.get("item"))
        if record.get("type") != "item" or not item:
            continue
        key = str(item.get("id") or len(items))
        ts, before, detail = items.get(key, (_when(record.get("ts")), {}, []))
        items[key] = (ts, {**before, **item}, record.get("detail") or detail)
    for ts, item, detail in items.values():
        kind = item.get("kind")
        if kind == "user_message":
            chat.turn("user", str(item.get("text") or ""), ts, {"kind": kind, "text": item.get("text")})
        elif kind in ("answer_markdown", "note"):
            chat.turn("assistant", str(item.get("markdown") or item.get("text") or ""), ts, item)
        elif kind == "step" and item.get("tool_name"):
            parts = [d for d in detail if isinstance(d, dict)]
            command = "\n".join(str(d.get("text") or "") for d in parts if d.get("kind") == "command")
            output = "\n".join(str(d.get("text") or "") for d in parts if d.get("kind") == "output")
            made = chat.call(item.get("id"), item["tool_name"],
                             {"command": command} if command else {"description": item.get("title")})
            if ts:
                chat.stamps.append(ts)
            chat.answer(made.call_id, output,
                        item.get("status") == "failed" or any(d.get("error") for d in parts))
    return chat.done()


def parse_copilot(path: Path) -> ParseResult:
    chat = _Chat("copilot", path.parent.name)
    for record in _records(path, chat):
        kind, data, ts = record.get("type"), _dict(record.get("data")), _when(record.get("timestamp"))
        if kind == "session.start":
            chat.session_id = str(data.get("sessionId") or chat.session_id)
            context = _dict(data.get("context"))
            chat.cwd, chat.branch = context.get("cwd"), context.get("branch")
        elif kind == "user.message":
            chat.turn("user", str(data.get("content") or ""), ts, {"content": data.get("content")})
        elif kind == "assistant.message":
            turn = chat.turn(
                "assistant", str(data.get("content") or ""), ts, {"content": data.get("content")},
                reasoning=_trim(str(data.get("reasoningText"))) if data.get("reasoningText") else None,
                model=data.get("model"), tokens_out=_opt_int(data.get("outputTokens")),
            )
            for request in data.get("toolRequests") or []:
                request = _dict(request)
                chat.call(request.get("toolCallId"), request.get("name"), request.get("arguments"), turn)
        elif kind == "tool.execution_complete":
            result = data.get("result") if data.get("success") else data.get("error") or data.get("result")
            text = result.get("content") or result.get("message") if isinstance(result, dict) else result
            chat.answer(data.get("toolCallId"), str(text or ""), data.get("success") is False)
    return chat.done()


def parse_pi(path: Path) -> ParseResult:
    chat = _Chat("pi", path.stem)
    for record in _records(path, chat):
        if record.get("type") == "session":
            chat.session_id = str(record.get("id") or chat.session_id)
            chat.cwd = record.get("cwd")
            continue
        message = _dict(record.get("message"))
        role, content, ts = message.get("role"), message.get("content"), _when(record.get("timestamp"))
        if role == "user":
            chat.turn("user", _texts(content), ts, message)
        elif role == "assistant":
            usage = _dict(message.get("usage"))
            turn = chat.turn(
                "assistant", _texts(content), ts, message,
                reasoning=_trim(_texts(content, "thinking", "thinking")) or None, model=message.get("model"),
                tokens_in=_opt_int(usage.get("input")), tokens_out=_opt_int(usage.get("output")),
                tokens_cache=_opt_int(usage.get("cacheRead")),
            )
            for block in content if isinstance(content, list) else []:
                if _dict(block).get("type") == "toolCall":
                    chat.call(block.get("id"), block.get("name"), block.get("arguments"), turn)
        elif role == "toolResult":
            chat.answer(message.get("toolCallId"), _texts(content), bool(message.get("isError")))
    return chat.done()


def parse_lmstudio(path: Path) -> ParseResult:
    chat = _Chat("lmstudio", path.name.removesuffix(".conversation.json"))
    saved = _json(path.read_text(encoding="utf-8", errors="replace"))
    if not isinstance(saved, dict):
        chat.bad_lines = 1
        return chat.done()
    started = _when(saved.get("createdAt"))
    model = _dict(saved.get("lastUsedModel")).get("identifier")
    for message in saved.get("messages") or []:
        versions = _dict(message).get("versions") or []
        index = _dict(message).get("currentlySelected") or 0
        if not versions:
            continue
        version = _dict(versions[index] if isinstance(index, int) and 0 <= index < len(versions) else versions[-1])
        if version.get("role") == "user":
            chat.turn("user", _texts(version.get("content")), started, version)
        elif version.get("role") == "assistant":
            steps = [_dict(s) for s in version.get("steps") or []]
            text = "".join(_texts(s.get("content"), joined="") for s in steps if s.get("type") == "contentBlock")
            chat.turn("assistant", text or _texts(version.get("content")), started, {"content": text}, model=model)
    return chat.done()


def parse_grok_bot(path: Path) -> ParseResult:
    """The daemon's transcripts carry no times, folder or tool results."""
    chat = _Chat("grok_bot", path.stem)
    for record in _records(path, chat):
        role = record.get("role")
        content = _dict(record.get("message")).get("content")
        if role == "user":
            text, kind = _classify_user(_texts(content))
            chat.turn("user", text, None, record, user_kind=kind)
        elif role == "assistant":
            turn = chat.turn("assistant", _texts(content), None, record)
            for block in content if isinstance(content, list) else []:
                if _dict(block).get("type") == "tool_use":
                    chat.call(block.get("id"), block.get("name"), block.get("input"), turn)
    return chat.done()


def _rows(path: Path, query: str) -> list[sqlite3.Row]:
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as con:
        con.row_factory = sqlite3.Row
        return con.execute(query).fetchall()


def parse_kiro_cli_db(path: Path) -> list[ParseResult]:
    results = []
    for row in _rows(path, "SELECT key, conversation_id, value FROM conversations_v2 ORDER BY conversation_id"):
        chat = _Chat("kiro_cli_db", str(row["conversation_id"]))
        chat.cwd = row["key"]
        for entry in _dict(_json(row["value"])).get("history") or []:
            user, assistant = _dict(_dict(entry).get("user")), _dict(_dict(entry).get("assistant"))
            content, ts = _dict(user.get("content")), _when(user.get("timestamp"))
            if "Prompt" in content:
                chat.turn("user", str(_dict(content["Prompt"]).get("prompt") or ""), ts, content)
            for result in _dict(content.get("ToolUseResults")).get("tool_use_results") or []:
                result = _dict(result)
                text = "\n".join(str(c.get("Text", c.get("Json", ""))) for c in result.get("content") or []
                                 if isinstance(c, dict))
                chat.answer(result.get("tool_use_id"), text, result.get("status") == "Error")
            reply = _dict(assistant.get("Response") or assistant.get("ToolUse"))
            if not reply:
                continue
            turn = chat.turn("assistant", str(reply.get("content") or ""), ts, reply)
            for use in reply.get("tool_uses") or []:
                use = _dict(use)
                chat.call(use.get("id"), use.get("name"), use.get("args"), turn)
        if chat.turns:
            results.append(chat.done())
    return results


def _grouped(agent: str, messages: Iterator[tuple[str, str, str, str | None]]) -> list[ParseResult]:
    """One session per chat id, from (chat id, role, text, time) already in order."""
    chats: dict[str, _Chat] = {}
    for chat_id, role, text, ts in messages:
        if role not in ("user", "assistant"):
            continue
        chats.setdefault(chat_id, _Chat(agent, chat_id)).turn(role, text, ts, {"role": role, "content": text})
    return [chat.done() for _, chat in sorted(chats.items())]


def parse_anythingllm(path: Path) -> list[ParseResult]:
    def messages():
        for row in _rows(path, "SELECT * FROM workspace_chats ORDER BY createdAt, id"):
            chat_id = str(row["workspaceId"]) if row["thread_id"] is None else f"{row['workspaceId']}-{row['thread_id']}"
            ts = _when(row["createdAt"])
            yield chat_id, "user", str(row["prompt"] or ""), ts
            yield chat_id, "assistant", str(_dict(_json(row["response"])).get("text") or ""), ts

    return _grouped("anythingllm", messages())


def parse_unsloth(path: Path) -> list[ParseResult]:
    rows = _rows(path, "SELECT thread_id, role, content_json, created_at FROM chat_messages ORDER BY created_at, id")
    return _grouped("unsloth", ((str(r["thread_id"]), r["role"], _texts(_json(r["content_json"])),
                                 _when(r["created_at"])) for r in rows))


def parse_omi_agent(path: Path) -> list[ParseResult]:
    rows = _rows(path, "SELECT conversation_id, role, content, created_at_ms FROM conversation_turns "
                       "ORDER BY conversation_id, turn_seq")
    return _grouped("omi_agent", ((str(r["conversation_id"]), r["role"], str(r["content"] or ""),
                                   _when(r["created_at_ms"])) for r in rows))
