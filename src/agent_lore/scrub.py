from __future__ import annotations
import json
import re
from dataclasses import dataclass

@dataclass(frozen=True)
class ScrubResult:
    text: str
    redactions: int

# Bump when a pattern is added or changed: ingest then re-reads every file so stored text is re-scrubbed.
VERSION = 3

# `export API_KEY=` and its kin, right after a written-out newline. The pattern that uses it closes the group.
_AFTER_NEWLINE = r"""(?i)((?<=\\n)[ \t]*(?:export[ \t]+|set[ \t]+|\$env:)?[A-Z0-9_]*(?:KEY|TOKEN|SECRET|PASSWORD)[A-Z0-9_]*[ \t]*[=:][ \t]*"""

_PATTERNS = [
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY(?: BLOCK)?-----.*?-----END [A-Z ]*PRIVATE KEY(?: BLOCK)?-----", re.S),
    re.compile(r"[sr]k_live_[A-Za-z0-9]{16,}"),
    re.compile(r"xai-[A-Za-z0-9]{20,}"),
    re.compile(r"(?i)(authorization\s*[:=]\s*basic\s+)[A-Za-z0-9+/=]{12,}"),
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
    # "api_token": "..." in JSON, also when the JSON is itself escaped inside a string
    re.compile(r"""(?i)(\\?["'][A-Za-z0-9_\-]*(?:api[_\-]?key|token|secret|password|passwd)\\?["']\s*:\s*\\?["'])[^"'\\\s]{8,}"""),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._+/=\-]{16,}"),
    # .env, export and YAML assignments, indented or not; a quoted value may hold spaces
    re.compile(r"""(?im)^([ \t]*(?:export[ \t]+|set[ \t]+|\$env:)?[A-Z0-9_]*(?:KEY|TOKEN|SECRET|PASSWORD)[A-Z0-9_]*[ \t]*[=:][ \t]*)(?:"[^"\n]{8,}"|'[^'\n]{8,}'|[^\s"']\S{7,})"""),
    # The same assignment after a written-out "\n", as in JSON quoted inside prose. The value's quotes are written
    # out too (\" or \\\"), so it stops at a quote or a backslash and leaves the surrounding text readable.
    re.compile(_AFTER_NEWLINE + r"""\\*["'])[^"'\\\n]{8,}"""),
    re.compile(_AFTER_NEWLINE + r""")[^\s"'\\]{8,}"""),
]

def scrub(text: str) -> ScrubResult:
    n = 0
    for pat in _PATTERNS:
        def _sub(m: re.Match, pat=pat) -> str:
            nonlocal n
            n += 1
            return f"{m.group(1) if pat.groups else ''}[REDACTED]"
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
        return {key: scrub_values(item) for key, item in value.items()}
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
