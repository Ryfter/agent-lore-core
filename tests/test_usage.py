import json
import sqlite3

from agent_lore.config import Config
from agent_lore.usage import (collect_others, collect_usage, lmstudio_logs, prune, scan, scan_ollama, scan_strata)

LOG = """[2026-12-20 10:00:00][DEBUG] Received request: POST to /v1/chat/completions with body {
  "model": "demo/model",
  "messages": [ { "role": "user", "content": "PRIVATE WORDS" } ]
}
[2026-12-20 10:00:00][INFO][demo/model] Running chat completion on conversation with 1 messages.
[2026-12-20 10:00:01][INFO][demo/model] Running chat completion on conversation with 1 messages.
[2026-12-20 10:00:04][INFO][demo/model] Generated prediction: {
  "choices": [ { "message": { "content": "PRIVATE \\"prompt_tokens\\": 999" } } ],
  "usage": {
    "prompt_tokens": 100,
    "completion_tokens": 20,
    "total_tokens": 120
  }
}
[2026-12-20 10:00:07][INFO][demo/model] Finished streaming response
[2026-12-20 10:01:00][DEBUG] Received request: POST to /v1/embeddings with body {
  "model": "demo/embed",
  "input": [ "PRIVATE WORDS" ]
}
"""


def _cfg(tmp_path):
    return Config(data_dir=tmp_path / "data", machine="m", dev_roots=[])


def _logs(tmp_path, text=LOG):
    folder = tmp_path / "server-logs" / "2026-12"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "2026-12-20.1.log").write_text(text)
    return folder.parent


def test_counts_calls_time_and_tokens(tmp_path):
    chat, embed = sorted(scan(_logs(tmp_path)), key=lambda r: r["kind"])
    assert (chat["requests"], chat["timed"], chat["seconds"]) == (2, 2, 10)
    assert (chat["with_tokens"], chat["prompt_tokens"], chat["completion_tokens"]) == (1, 100, 20)
    assert (embed["model"], embed["requests"]) == ("demo/embed", 1)


def test_no_prompt_text_is_kept_and_a_purged_log_loses_nothing(tmp_path):
    cfg, logs = _cfg(tmp_path), _logs(tmp_path)
    first = collect_usage(cfg, logs)
    assert first["models"]["demo/model"] == {"requests": 2, "avg_seconds": 5.0, "tokens": 120,
                                             "requests_with_tokens": 1}
    kept = cfg.data_dir / "reports" / "lmstudio-usage-m.csv"
    assert "PRIVATE" not in kept.read_text()
    (logs / "2026-12" / "2026-12-20.1.log").unlink()
    assert collect_usage(cfg, logs) == first


def test_old_logs_are_deleted_only_after_they_are_counted(tmp_path):
    cfg, logs = _cfg(tmp_path), _logs(tmp_path)
    old = logs / "2026-12" / "2026-12-20.1.log"
    other = old.with_name("notes.log")
    other.write_text("not one of LM Studio's")
    assert collect_usage(cfg, logs)["logs_removed"] == 0 and old.exists()  # off unless asked for
    cfg = Config(data_dir=cfg.data_dir, machine="m", dev_roots=[], lmstudio_log_days=1)  # the sample log is dated in the past
    result = collect_usage(cfg, logs)
    assert result["logs_removed"] == 1 and not old.exists() and other.exists()
    assert result["models"]["demo/model"]["requests"] == 2


def test_recent_logs_stay(tmp_path):
    from datetime import date
    logs = _logs(tmp_path)
    assert prune(logs, 14, today=date(2027, 1, 3)) == 0  # exactly 14 days old
    assert prune(logs, 14, today=date(2027, 1, 4)) == 1


def test_no_logs_writes_nothing(tmp_path):
    assert collect_usage(_cfg(tmp_path), tmp_path / "none")["path"] is None
    assert not (tmp_path / "data").exists()


def test_ollama_calls_go_to_the_model_loaded_before_them(tmp_path):
    models = tmp_path / "models"
    manifest = models / "manifests" / "registry.ollama.ai" / "library" / "demo" / "7b"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"layers": [{"digest": "sha256:abc123def456"}]}))
    logs = tmp_path / "ollama"
    logs.mkdir()
    (logs / "server.log").write_text(f"""time=2026-12-22T15:00:00 level=INFO msg="starting"
time=2026-12-22T15:00:01 level=INFO msg="using llama-server for model" model={tmp_path}/moved-away/blobs/sha256-abc123def456
time=2026-12-22T15:00:02 level=INFO msg="using llama-server for model" model={models}/blobs/sha256-abc123def456
slot   operator(): id  0 | task 1 | new prompt, n_ctx_slot = 4096, n_keep = 0, task.n_tokens = 40
slot print_timing: id  0 | task 1 | prompt eval time =     10.0 ms /    40 tokens
slot print_timing: id  0 | task 1 |        eval time =    100.0 ms /     7 tokens
[GIN] 2026/12/22 - 15:00:05 | 200 |    1m3s |       127.0.0.1 | POST     "/v1/chat/completions"
[GIN] 2026/12/22 - 15:00:06 | 200 |    2.7ms |       127.0.0.1 | POST     "/api/generate"
[GIN] 2026/12/22 - 15:00:07 | 200 |    4.0ms |       127.0.0.1 | POST     "/api/show"
""")
    (only,) = scan_ollama(logs)
    assert (only["model"], only["requests"], only["seconds"]) == ("demo:7b", 1, 63)
    assert (only["prompt_tokens"], only["completion_tokens"]) == (40, 7)


def test_strata_counts_reply_tokens(tmp_path):
    (tmp_path / "app-1.server.log").write_text("""[strata] Demo4-35B: ready
[strata] answering: 9 of max 65536 tokens, 1.0 tok/s, 1 s
[strata] done: 1072 tokens in 6 s (251.8 tok/s) (stop, cancel=False)
[strata] done: 36 tokens in 2 s (261.6 tok/s) (stop, cancel=False)
""")
    (only,) = scan_strata(tmp_path)
    assert (only["model"], only["requests"], only["completion_tokens"], only["seconds"]) == ("Demo4-35B", 2, 1108, 8)


def test_unsloth_reads_only_the_numbers_of_saved_replies(tmp_path):
    db = tmp_path / ".unsloth" / "studio" / "studio.db"
    db.parent.mkdir(parents=True)
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE chat_messages (role TEXT, content_json TEXT, metadata_json TEXT, created_at INTEGER)")
    meta = {"modelId": "demo/model", "timing": {"durationMs": 2500}, "usage": {"promptTokens": 5, "completionTokens": 9}}
    con.execute("INSERT INTO chat_messages VALUES ('assistant', 'PRIVATE WORDS', ?, 1797940800000)", [json.dumps(meta)])
    con.commit()
    con.close()
    result = collect_others(_cfg(tmp_path), home=tmp_path)
    assert result["unsloth"]["models"]["demo/model"]["tokens"] == 14
    assert "PRIVATE" not in (tmp_path / "data" / "reports" / "unsloth-usage-m.csv").read_text()


def test_a_moved_lm_studio_folder_is_followed(tmp_path):
    assert lmstudio_logs(tmp_path) == tmp_path / ".lmstudio" / "server-logs"
    (tmp_path / ".lmstudio-home-pointer").write_text(f"{tmp_path / 'elsewhere'}\n")
    assert lmstudio_logs(tmp_path) == tmp_path / "elsewhere" / "server-logs"
