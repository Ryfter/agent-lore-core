"""Fixes from the pre-release review."""
import json
import os
import shutil
import time

import pytest

from agent_lore import collect
from agent_lore.diary_render import reopen
from agent_lore.ingest import _scrub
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


def test_a_secret_in_json_typed_or_returned_by_a_tool_is_removed():
    pasted = json.dumps({"note": "line\nexport API_KEY=hunter2hunter2"})
    for text in (pasted, f"here is my config: {pasted} thanks"):
        clean = _scrub(text)
        assert "hunter2" not in clean
        assert clean.endswith(('"}', "thanks"))  # the quoting around it survives


def test_a_leftover_temp_file_is_replaced_not_reused(tmp_path, symlinks):
    src, dest, outside = tmp_path / "src", tmp_path / "dest", tmp_path / "outside"
    src.write_text("new")
    outside.write_text("untouched")
    (tmp_path / "dest.copy-tmp").symlink_to(outside)
    collect._copy(src, dest)
    assert outside.read_text() == "untouched" and not dest.is_symlink() and dest.read_text() == "new"


ASSIGNMENTS = [f"{lead}{name}{sep}{quote}{SECRET}{quote}"
               for lead in ("", "export ", "  ", "set ", "$env:")
               for name, sep in (("API_KEY", "="), ("DB_PASSWORD", " = "), ("auth_token", ": "))
               for quote in ("", '"', "'")
               for SECRET in ("Zq9xWv7uTs5r",)]


def _wrappings(assignment):
    inner = "line\n" + assignment + "\nend"
    obj = json.dumps({"note": inner})
    yield assignment
    yield inner
    yield obj
    yield f"cfg: {obj} end"
    yield f"command failed: {obj}"
    yield json.dumps({"result": obj})
    yield json.dumps({"result": f"output was {obj}"})
    yield f"cfg: {json.dumps({'result': obj})}"
    yield json.dumps([{"content": [{"text": f"see {obj}"}]}])


def test_no_wrapping_of_an_assignment_lets_the_secret_through():
    leaked = [text for a in ASSIGNMENTS for text in _wrappings(a) if "Zq9xWv7uTs5r" in _scrub(text)]
    assert leaked == []


def test_redacting_keeps_json_readable():
    for assignment in ASSIGNMENTS:
        obj = json.dumps({"note": "line\n" + assignment, "n": 1})
        assert json.loads(_scrub(obj))["n"] == 1
        inside = _scrub(f"cfg: {obj} end")
        assert json.loads(inside.removeprefix("cfg: ").removesuffix(" end"))["n"] == 1


FAKE = "Zq9xWv7uTs5r"


@pytest.mark.parametrize("text", [
    json.dumps({"password": "correct horse battery"}),
    json.dumps({"password": "correct horse battery"}, indent=2),
    'cfg: {"password": "correct horse battery"} end',
    json.dumps({"api_key": "correct\thorse"}),
    json.dumps({"password": 'abcd"efghijkl'}),
    json.dumps({"result": json.dumps({"token": "correct horse battery"})}),
])
def test_a_sensitive_json_field_is_redacted_whole(text):
    out = _scrub(text)
    assert not any(part in out for part in ("horse", "battery", "efghijkl"))


@pytest.mark.parametrize("name", ["AWS_SECRET_ACCESS_KEY", "SECRET_ACCESS_KEY", "secret_key", "private_key",
                                  "AUTH_KEY", "ACCESS_KEY", "API_KEY_ID", "password1", "client_secret_value"])
def test_sensitive_json_names_need_not_end_with_the_keyword(name):
    assert FAKE not in _scrub(json.dumps({name: FAKE}))
    assert FAKE not in _scrub(f'cfg: {{"{name}": "{FAKE}"}} end')


@pytest.mark.parametrize("assignment", [f"API_KEY={FAKE}", f'API_KEY="{FAKE}"', f"DB_PASSWORD={FAKE}"])
def test_an_assignment_that_is_a_whole_json_string_is_redacted(assignment):
    obj = json.dumps({"note": assignment})
    for text in (f"cfg: {obj} end", f"command failed: {obj}", json.dumps({"result": f"output was {obj}"}),
                 json.dumps([{"content": [{"text": f"see {obj}"}]}])):
        assert FAKE not in _scrub(text), text


@pytest.mark.parametrize("text", [
    f"Server=db;Password={FAKE};Uid=app",
    json.dumps({"result": f"Server=db;Password={FAKE};Uid=app"}),
    f"the password={FAKE} please",
    f"failed PASSWORD={FAKE}",
    f"run --api-key={FAKE} --verbose",
    json.dumps({f"API_KEY={FAKE}": "ok"}),
])
def test_a_mid_line_assignment_is_redacted(text):
    assert FAKE not in _scrub(text)


@pytest.mark.parametrize("text", [
    "sorted(rows, key=operator.itemgetter(1))",
    "call(max_tokens=max_tokens_default)",
    "use token = tokenizer.encode(text)",
    '{"max_tokens": "unlimited-output", "primary_key": "customer_id"}',
    '{"api_key_env": "OPENAI_API_KEY", "secret_file": "/etc/app/secret.txt"}',
])
def test_ordinary_code_stays_readable(text):
    assert _scrub(text) == text


def test_redacted_keys_do_not_swallow_each_other():
    out = json.loads(_scrub(json.dumps({f"API_KEY={FAKE}": 1, "API_KEY=Aa1Bb2Cc3Dd4": 2})))
    assert sorted(out.values()) == [1, 2]


def test_a_long_identifier_does_not_stall_the_scrubber():
    start = time.monotonic()
    _scrub("password" * 100_000 + ' "' + "token" * 100_000)
    assert time.monotonic() - start < 10


@pytest.mark.parametrize("text", [
    f"passwd: {FAKE}", f"pwd: {FAKE}", f"MYSQL_PWD: {FAKE}", f"api-key: {FAKE}", f"X-Api-Key: {FAKE}",
    f"client-secret: {FAKE}", json.dumps({"note": f"passwd: {FAKE}", "n": 1}),
    f"MYSQL_PWD={FAKE}", f"export MYSQL_PWD={FAKE}", f"db_pwd={FAKE}", json.dumps({"MYSQL_PWD": FAKE}),
    f"passphrase={FAKE}", f"passphrase: {FAKE}", json.dumps({"passphrase": FAKE}),
    json.dumps({"APP_KEY": "base64:" + FAKE}), json.dumps({"signing_key": FAKE}), json.dumps({"openai_key": FAKE}),
    f"Authorization: token {FAKE}ABCD", f"PWD={FAKE}",
])
def test_the_usual_names_and_headers_are_redacted(text):
    assert FAKE not in _scrub(text)


def test_an_escaped_quote_does_not_end_a_password_inside_prose():
    out = _scrub('cfg: {"password": "abcd\\"efghijklZZ"} end')
    assert "efghijkl" not in out and out.endswith("} end")


@pytest.mark.parametrize("text", [
    "tokenizer = AutoTokenizer.from_pretrained(name)",
    '{"secretary": "Ada Lovelace Extra"}',
    "PWD=/srv/someone/project",
    "OLDPWD=/srv/someone/project",
    r"PWD=C:\work\someone",
    json.dumps({"PWD": "/srv/someone/project"}),
    '{"cache_key": "views/start/page", "primary_key": "customer_id"}',
])
def test_names_that_only_look_secret_stay_readable(text):
    assert _scrub(text) == text


def test_unclosed_private_key_headers_do_not_stall_the_scrubber():
    start = time.monotonic()
    _scrub("-----BEGIN PRIVATE KEY-----\nAAAA\n" * 20_000)
    assert time.monotonic() - start < 10
