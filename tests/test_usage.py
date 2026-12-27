from agent_lore.config import Config
from agent_lore.usage import collect_usage, prune, scan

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
