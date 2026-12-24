"""Read the quiet-control status page.

The URL contains a secret, so this module never logs or prints it.
"""
from __future__ import annotations

import httpx

# A hung page must not hold the night run. Connection failures return at once.
_TIMEOUT_S = 10


def quiet_on(url: str, get=httpx.get) -> bool | None:
    """True when quiet is on, False when it is not, None when the page cannot be read."""
    try:
        resp = get(url, timeout=_TIMEOUT_S)
    except Exception:
        return None
    if getattr(resp, "status_code", None) != 200:
        return None
    body = getattr(resp, "text", None) or ""
    if 'class="s">Quiet until' in body:
        return True
    if 'class="s">Not quiet' in body:
        return False
    return None
