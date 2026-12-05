# tests/test_scrub.py
from agent_lore.scrub import scrub
SECRETS = ["sk-ant-api03-" + "A"*80, "sk-proj-" + "b"*48, "ghp_" + "c"*36, "github_pat_" + "d"*60,
           "AKIA" + "E"*16, "xoxb-1234567890-" + "f"*24, "AIza" + "g"*35, "sk-or-v1-" + "h"*64]
def test_all_known_secret_shapes_are_redacted():
    for s in SECRETS:
        r = scrub(f"key is {s} ok"); assert s not in r.text, s; assert r.redactions >= 1
def test_env_assignment_and_bearer_redacted():
    r = scrub('OPENAI_API_KEY=abc123def456ghi789\nAuthorization: Bearer eyJhbGciOiJIUzI1NiJ9.x.y')
    assert "abc123def456ghi789" not in r.text and "eyJhbGciOiJIUzI1NiJ9" not in r.text
def test_private_key_block_redacted():
    assert "AAAA" not in scrub("-----BEGIN OPENSSH PRIVATE KEY-----\nAAAA\n-----END OPENSSH PRIVATE KEY-----").text
def test_plain_text_untouched():
    t = "Read file /Users/user/Dev/x.py and fix the bug"; r = scrub(t); assert r.text == t and r.redactions == 0
