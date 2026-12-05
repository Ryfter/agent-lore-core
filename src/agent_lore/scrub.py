from __future__ import annotations
import re
from dataclasses import dataclass

@dataclass(frozen=True)
class ScrubResult:
    text: str
    redactions: int

# Bump when a pattern is added or changed: ingest then re-reads every file so stored text is re-scrubbed.
VERSION = 2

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
    re.compile(r"([a-z][a-z0-9+.\-]*://[^\s/:@\"']*:)[^\s/@\"']{3,}(?=@)"),  # password in a URL
    # "api_token": "..." in JSON, also when the JSON is itself escaped inside a string
    re.compile(r"""(?i)(\\?["'][A-Za-z0-9_\-]*(?:api[_\-]?key|token|secret|password|passwd)\\?["']\s*:\s*\\?["'])[^"'\\\s]{8,}"""),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._+/=\-]{16,}"),
    # .env, export and YAML assignments, indented or not; a quoted value may hold spaces
    re.compile(r"""(?im)^([ \t]*(?:export[ \t]+|set[ \t]+|\$env:)?[A-Z0-9_]*(?:KEY|TOKEN|SECRET|PASSWORD)[A-Z0-9_]*[ \t]*[=:][ \t]*)(?:"[^"\n]{8,}"|'[^'\n]{8,}'|[^\s"']\S{7,})"""),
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
