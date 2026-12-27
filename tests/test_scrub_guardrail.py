"""Guardrail: every kind of secret, in every way it turns up. Add a row when a new one gets through."""
import pytest

from agent_lore.scrub import scrub_json

VALUE = "Zk3Fake9Value7Only5ForTests1Q"
BASIC = "ZmFrZTpmYWtlLW9ubHktbm90LXJlYWw="
NAMES = ("password", "access_token", "client_secret", "api_key")
FORMS = {
    "json": '{{"{name}": "{value}"}}',
    "escaped json": 'tool said "{{\\"{name}\\": \\"{value}\\"}}"',
    "env": "export {upper}={value}",
    "assignment": "run --{name}={value} --verbose",
    "chat": "the {name}: {value} is what I used",
    "url": "https://example.invalid/x?{name}={value}&next=1",
}
CASES = [(f"{name} {form}", text.format(name=name, upper=name.upper(), value=VALUE), VALUE)
         for name in NAMES for form, text in FORMS.items()]
CASES += [
    ("basic header", f"Authorization: Basic {BASIC}", BASIC),
    ("basic json", f'{{"Authorization": "Basic {BASIC}"}}', BASIC),
    ("basic escaped json", f'sent "{{\\"authorization\\": \\"Basic {BASIC}\\"}}"', BASIC),
    ("cookie", f"Cookie: theme=light; sessionid={VALUE}", VALUE),
    ("set-cookie", f"Set-Cookie: auth_token={VALUE}; HttpOnly", VALUE),
    ("bearer", f"Authorization: Bearer {VALUE}", VALUE),
    ("url password", f"https://someone:{VALUE}@example.invalid/x", VALUE),
]


@pytest.mark.parametrize(("label", "text", "secret"), CASES, ids=[c[0] for c in CASES])
def test_secret_is_redacted(label, text, secret):
    assert secret not in scrub_json(text)


@pytest.mark.parametrize("text", [
    "Cookie: theme=light; lang=en-US", "the cookie: recipe needs 2 eggs", '{"max_tokens": 4096}',
    "Authorization: Basic auth is described in the docs", "PWD=/home/user/project",
])
def test_ordinary_text_is_left_alone(text):
    assert scrub_json(text) == text
