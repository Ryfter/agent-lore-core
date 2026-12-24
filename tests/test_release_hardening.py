"""Fixes from the pre-release review."""
import json
import os
import shutil

from agent_lore import collect
from agent_lore.diary_render import reopen
from agent_lore.scrub import printable, scrub_json


def test_a_secret_inside_an_encoded_string_is_removed():
    raw = json.dumps({"content": "settings:\nDB_PASSWORD=hunter2hunter2\nend"})
    clean = scrub_json(raw)
    assert "hunter2" not in clean
    assert json.loads(clean)["content"].startswith("settings:\nDB_PASSWORD=[REDACTED]")


def test_json_without_a_secret_is_left_byte_for_byte():
    raw = '{"a":  [1, "café"]}'
    assert scrub_json(raw) == raw
    assert scrub_json("not json") == "not json"


def test_control_characters_are_shown_not_sent():
    assert printable("a\x1b[2J\tb\n") == "a\\u001b[2J\tb\n"


def test_no_resume_command_for_an_id_a_shell_would_read():
    assert reopen("claude_code", "abc-123", "laptop", None)
    for bad in ("x; rm -r ~", "$(id)", "-p", "a b", ""):
        assert reopen("claude_code", bad, "laptop", None) is None


def test_a_failed_copy_keeps_the_last_good_one(tmp_path, monkeypatch):
    src, dest = tmp_path / "src", tmp_path / "dest"
    src.write_text("new")
    dest.write_text("good")

    def full_disk(a, b):
        b.write_text("ne")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(shutil, "copyfile", full_disk)
    try:
        collect._copy(src, dest)
    except OSError:
        pass
    assert dest.read_text() == "good"
    assert set(os.listdir(tmp_path)) == {"src", "dest"}


def test_json_inside_json_is_scrubbed():
    args = json.dumps({"cmd": "echo hi\nexport API_KEY=hunter2hunter2"})
    assert "hunter2" not in scrub_json(json.dumps({"payload": {"arguments": args}}))


def test_odd_json_is_scrubbed_as_text_instead_of_crashing():
    deep = "[" * 3000 + "]" * 3000
    assert scrub_json(deep) == deep
    big = '{"n": ' + "9" * 5000 + "}"
    assert scrub_json(big) == big
