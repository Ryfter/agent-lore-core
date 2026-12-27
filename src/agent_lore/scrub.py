from __future__ import annotations
import json
import re
from dataclasses import dataclass

@dataclass(frozen=True)
class ScrubResult:
    text: str
    redactions: int

# Bump when a pattern is added or changed: ingest then re-reads every file so stored text is re-scrubbed.
VERSION = 6

# `export API_KEY=` and its kin, right after a written-out newline. The pattern that uses it closes the group.
_AFTER_NEWLINE = r"""(?i)((?<=\\n)[ \t]*(?:export[ \t]+|set[ \t]+|\$env:)?[A-Z0-9_\-]{0,80}(?:KEY|TOKEN(?!IZ)|SECRET(?!AR)|PASSWORD|PASSWD|PASSPHRASE|PWD)[A-Z0-9_\-]{0,80}[ \t]*[=:][ \t]*"""

# Names that hold a secret wherever they appear, not only at the start of a line. `token` only at the end, so that
# `max_tokens` and `tokenizer` stay readable; `..._env`, `_file`, `_path` and `_url` name a place, not the secret.
_STEMS = (r"(?:password|passwd|passphrase|(?<=[_\-])pwd|secret(?!ar)|api[_\-]?key|access[_\-]?key|private[_\-]?key"
          r"|auth[_\-]?key|(?:app|signing|master|encryption|openai|anthropic)[_\-]key)")
_NAME = (r"(?:[A-Za-z0-9_\-]{0,60}?" + _STEMS + r"(?![A-Za-z0-9_\-]{0,40}?[_\-](?:env|file|path|url)(?![A-Za-z0-9_\-]))"
         r"[A-Za-z0-9_\-]{0,40}+|[A-Za-z0-9_\-]{0,60}?token(?![A-Za-z0-9_\-])|pwd(?![A-Za-z0-9_\-]))")
_SENSITIVE = re.compile(r"(?i)" + _NAME)
_START = r"(?<![A-Za-z0-9_\-])"

_PATTERNS = [
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY(?: BLOCK)?-----(?:(?!-----BEGIN ).)*?-----END [A-Z ]*PRIVATE KEY(?: BLOCK)?-----", re.S),
    re.compile(r"[sr]k_live_[A-Za-z0-9]{16,}"),
    re.compile(r"xai-[A-Za-z0-9]{20,}"),
    # As a header, or as a JSON field (also inside an escaped string).
    re.compile(r"""(?i)(authorization\\{0,7}["']?\s*[:=]\s*\\{0,7}["']?(?:basic|token)\s+)[A-Za-z0-9+/=]{12,}"""),
    # A session cookie: the names are fixed by web frameworks, not by our secret words.
    re.compile(r"(?i)(\b(?:set-)?cookie\s*:[^\n\"']{0,300}?\b[\w.\-]{0,40}?(?:sess(?:ion)?(?:[_\-]?id)?|sid|auth|token)=)"
               r"(?!\[REDACTED\])[^;\s\"'\\]{8,}"),
    re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}"),
    re.compile(r"sk-or-v1-[A-Za-z0-9]{20,}"),
    re.compile(r"sk-(?:proj-)?[A-Za-z0-9_\-]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"xox[abprs]-[A-Za-z0-9\-]{10,}"),
    re.compile(r"AIza[0-9A-Za-z_\-]{30,}"),
    re.compile(r"ASIA[0-9A-Z]{16}"),
    re.compile(r"glpat-[A-Za-z0-9_\-]{20,}"),
    re.compile(r"npm_[A-Za-z0-9]{36}"),
    re.compile(r"pypi-[A-Za-z0-9_\-]{40,}"),
    re.compile(r"eyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}"),  # JWT
    re.compile(r"([a-z][a-z0-9+.\-]{0,30}://[^\s/:@\"']*:)[^\s/@\"']{3,}(?=@)"),  # password in a URL
    # A plain "password": "..." inside other text: read the value's escapes, so a quoted quote does not end it.
    re.compile(r'(?i)((?<!\\)"' + _NAME + r'"\s*:\s*")(?!\[REDACTED\])(?:\\.|[^"\\\n]){8,}+(?=")'),
    # "api_token": "..." in JSON, also when the JSON is itself escaped inside a string. The value may hold spaces.
    re.compile(r"(?i)(\\{0,7}[\"']" + _NAME + r"""\\{0,7}["']\s*:\s*\\{0,7}["'])(?!\[REDACTED\])[^"'\\\n]{8,}"""),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._+/=\-]{16,}"),
    # .env, export and YAML assignments, indented or not; a quoted value may hold spaces
    re.compile(r"""(?im)^([ \t]*(?:export[ \t]+|set[ \t]+|\$env:)?[A-Z0-9_\-]{0,80}(?:KEY|TOKEN(?!IZ)|SECRET(?!AR)|PASSWORD|PASSWD|PASSPHRASE|PWD)[A-Z0-9_\-]{0,80}[ \t]*[=:][ \t]*)(?:"[^"\n]{8,}"|'[^'\n]{8,}'|[^\s"']\S{7,})"""),
    # The same assignment after a written-out "\n", as in JSON quoted inside prose. The value's quotes are written
    # out too (\" or \\\"), so it stops at a quote or a backslash and leaves the surrounding text readable.
    re.compile(_AFTER_NEWLINE + r"""\\*["'])[^"'\\\n]{8,}"""),
    re.compile(_AFTER_NEWLINE + r""")[^\s"'\\]{8,}"""),
    # `name=value` in the middle of a line: connection strings, command flags, log messages. A quoted value may
    # hold spaces. An unquoted one that runs into "(" or "[" is code, not a secret.
    re.compile(r"(?i)(" + _START + _NAME + r"""[ \t]*=[ \t]*\\{0,7}["'])(?!\[REDACTED\])[^"'\\\n]{8,}"""),
    re.compile(r"(?i)(" + _START + _NAME + r"""[ \t]*=[ \t]*)(?!\[REDACTED\])[^\s"'\\;,&()<>{}\[\]]{8,}+(?![(\[])"""),
    # `name: value` mid-line, as people type it in a chat. Only a value holding a digit, so prose stays readable.
    re.compile(r"(?i)(" + _START + _NAME + r"""[ \t]*:[ \t]+["']?)(?=[^\s"'\\;,&()<>{}\[\]]*\d)[^\s"'\\;,&()<>{}\[\]]{8,}+(?![(\[])"""),
]

# `PWD` alone is the shell's working directory far more often than a password: keep it when it holds a path.
_PWD_LEAD = re.compile(r"""(?i)(?<![A-Za-z0-9_\-])(?:old)?pwd\\*["']?\s*[=:]\s*\\*["']?$""")
_PATH = re.compile(r"""[\\"']*(?:[/~]|[A-Za-z]:\\)""")


def scrub(text: str) -> ScrubResult:
    n = 0
    for pat in _PATTERNS:
        def _sub(m: re.Match, pat=pat) -> str:
            nonlocal n
            lead = m.group(1) if pat.groups else ""
            if _PWD_LEAD.search(lead) and _PATH.match(m.group(0), len(lead)):
                return m.group(0)
            n += 1
            return f"{lead}[REDACTED]"
        text = pat.sub(_sub, text)
    return ScrubResult(text, n)


def scrub_values(value: object) -> object:
    """Every string inside decoded JSON, scrubbed. Line-anchored rules cannot see into an encoded string."""
    if isinstance(value, str):
        # Tool arguments are often JSON inside JSON, so look one layer further down each time.
        return scrub_json(value) if value.lstrip().startswith(("{", "[")) else scrub(value).text
    if isinstance(value, list):
        return [scrub_values(item) for item in value]
    if isinstance(value, dict):
        out: dict = {}
        for key, item in value.items():
            name = scrub(key).text
            while name in out:  # two keys that redact to the same text must not overwrite each other
                name += "+"
            # The key says what the value is, so take it whole: no pattern would know a bare passphrase.
            if isinstance(item, str) and len(item) >= 8 and _SENSITIVE.fullmatch(key) and not (
                    key.lower() in ("pwd", "oldpwd") and _PATH.match(item)):
                out[name] = "[REDACTED]"
            else:
                out[name] = scrub_values(item)
        return out
    return value


def scrub_json(text: str) -> str:
    """`scrub`, after first scrubbing inside the strings when the text is a JSON object or list."""
    try:
        data = json.loads(text)
        if isinstance(data, (dict, list)):
            clean = scrub_values(data)
            if clean != data:
                text = json.dumps(clean, ensure_ascii=False)
    except (ValueError, RecursionError):  # not JSON, a huge number, or nested too deep: scrub it as plain text
        pass
    return scrub(text).text


def printable(text: str) -> str:
    """Control characters shown as \\uXXXX, so transcript text cannot drive the terminal."""
    return "".join(c if c in "\n\t" or c.isprintable() else f"\\u{ord(c):04x}" for c in text)
