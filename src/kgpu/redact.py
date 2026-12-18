"""Remove credentials from any text before kgpu prints or stores it.

Two layers: exact values registered at runtime (the active token or key), and patterns for credential shapes
that may appear in server responses or URLs (Kaggle access tokens, JWTs, bearer headers, Jupyter tokens).
"""

from __future__ import annotations

import re

MASK = "<redacted>"

_PATTERNS = [
    re.compile(r"KGAT_[A-Za-z0-9_\-]{8,}"),  # Kaggle access tokens
    # JWT (3 parts) and JWE (5 parts; "dir" JWEs have an EMPTY second part, e.g. the Jupyter proxy token)
    re.compile(r"eyJ[A-Za-z0-9_\-]{8,}(?:\.[A-Za-z0-9_\-]*){2,4}"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-~+/=]{8,}"),
    re.compile(r"(?i)([?&](?:token|key|access_token)=)[^&\s\"']+"),
]

_known_secrets: set[str] = set()


def register_secret(value: str | None) -> None:
    """Remember a secret value so every later redact() call removes it. Short values are ignored."""
    if value and len(value) >= 8:
        _known_secrets.add(value)


def redact(text: str) -> str:
    """Return text with every registered secret and every credential-shaped string masked."""
    for secret in _known_secrets:
        if secret in text:
            text = text.replace(secret, MASK)
    for pattern in _PATTERNS:
        # Patterns with a group keep that prefix (e.g. "Bearer ", "?token=") and mask only the value.
        text = pattern.sub(lambda m: m.group(1) + MASK, text) if pattern.groups else pattern.sub(MASK, text)
    return text
