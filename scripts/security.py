"""
security.py - Input hardening for scanning untrusted codebases.

Three responsibilities:
1. Identify credential-like files that must never be scanned.
2. Redact secrets and credentials from text before it reaches a prompt or dataset.
3. Sanitize untrusted text so it cannot break out of the prompt wrapper.
"""

from __future__ import annotations

import re

REDACTED = "[REDACTED]"

# Directories that commonly hold credentials or key material.
SKIP_SECRET_DIRS: frozenset[str] = frozenset(
    {".ssh", ".aws", ".gnupg", ".azure", ".kube", ".docker", ".password-store"}
)

_SECRET_EXACT_NAMES: frozenset[str] = frozenset(
    {
        ".env",
        ".npmrc",
        ".pypirc",
        ".netrc",
        "_netrc",
        ".htpasswd",
        ".git-credentials",
        "credentials",
        "credentials.json",
        "credentials.yaml",
        "credentials.yml",
        "secrets.json",
        "secrets.yaml",
        "secrets.yml",
        "token.json",
    }
)

_SECRET_SUFFIXES: tuple[str, ...] = (
    ".pem",
    ".key",
    ".p12",
    ".pfx",
    ".jks",
    ".keystore",
    ".kdbx",
    ".ppk",
    ".ovpn",
    ".secret",
    ".secrets",
)

_SECRET_NAME_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^service[-_]?account.*\.json$", re.IGNORECASE),
    re.compile(r"firebase-adminsdk.*\.json$", re.IGNORECASE),
    re.compile(r"\.(?:secret|credential)s?\.(?:json|ya?ml|toml|ini)$", re.IGNORECASE),
    re.compile(r"^id_(?:rsa|dsa|ecdsa|ed25519)(?:\.pub)?$", re.IGNORECASE),
)


def is_secret_file(name: str) -> bool:
    """Return True when *name* (a basename) looks like a file holding credentials."""
    lowered = name.lower()
    if lowered == ".env.example":
        return False
    if lowered in _SECRET_EXACT_NAMES:
        return True
    if lowered.startswith(".env"):
        return True
    if lowered.endswith(_SECRET_SUFFIXES):
        return True
    return any(pattern.search(name) for pattern in _SECRET_NAME_PATTERNS)


# ---------------------------------------------------------------------------
# Secret redaction
# ---------------------------------------------------------------------------

_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.DOTALL,
)

_URL_CREDENTIALS_RE = re.compile(
    r"(?P<scheme>[a-zA-Z][a-zA-Z0-9+.\-]*://)(?P<user>[^/\s:@]+):(?P<password>[^/\s@]+)@"
)

_TOKEN_PATTERNS: tuple[re.Pattern[str], ...] = (
    # OpenAI / Anthropic style secret keys
    re.compile(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_\-]{16,}\b"),
    # Stripe style keys
    re.compile(r"\b(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{16,}\b"),
    # GitHub tokens
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    # AWS access key IDs
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    # Google API keys
    re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}\b"),
    # Slack tokens
    re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}\b"),
    # Hugging Face tokens
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    # JSON Web Tokens
    re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\b"),
)

_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{16,}")

_ASSIGNMENT_RE = re.compile(
    r"""(?P<kq>["']?)(?<![A-Za-z0-9_])(?P<key>[A-Za-z0-9_]*(?:API_?KEY|SECRET|TOKEN|PASSWORD|PASSWD|ACCESS_?KEY|ACCOUNT_?KEY|PRIVATE_KEY|CLIENT_SECRET|AUTH_KEY|CREDENTIAL)[A-Za-z0-9_]*)(?P=kq)(?P<sep>\s*[:=]\s*)(?P<vq>["']?)(?P<val>[^\s"'`,;(){}\[\]]{6,})(?P=vq)""",
    re.IGNORECASE,
)

_PLACEHOLDER_PREFIXES: tuple[str, ...] = (
    "your_",
    "your-",
    "yourkey",
    "replace_",
    "replace-",
    "changeme",
    "change_me",
    "placeholder",
    "dummy",
    "example",
    "sample",
    "redacted",
    "***",
    "xxx",
    "<",
    "${",
    "{{",
    "(",
)

_PLACEHOLDER_EXACT: frozenset[str] = frozenset(
    {"none", "null", "true", "false", "undefined", "required", "optional", "string", "str", "int"}
)

_REFERENCE_RE = re.compile(
    r"^(?:process\.env|import\.meta\.env|os\.environ|env\.|config\.|settings\.|secrets\.|self\.|this\.)"
)


def _looks_like_reference(value: str) -> bool:
    return bool(_REFERENCE_RE.match(value))


def _looks_like_placeholder(value: str) -> bool:
    lowered = value.lower()
    if lowered in _PLACEHOLDER_EXACT:
        return True
    if any(lowered.startswith(prefix) for prefix in _PLACEHOLDER_PREFIXES):
        return True
    return set(lowered) <= set("*xX.-_0")


def _redact_assignment(match: re.Match[str]) -> str:
    value = match.group("val")
    if _looks_like_placeholder(value) or _looks_like_reference(value):
        return match.group(0)
    # Values followed by "(" or "[" are calls or lookups, not literal secrets.
    if match.string[match.end() : match.end() + 1] in {"(", "["}:
        return match.group(0)
    key_quote = match.group("kq")
    val_quote = match.group("vq")
    return (
        f"{key_quote}{match.group('key')}{key_quote}{match.group('sep')}"
        f"{val_quote}{REDACTED}{val_quote}"
    )


def redact_secrets(text: str) -> str:
    """Return *text* with common secret shapes replaced by ``[REDACTED]``.

    This is a best-effort safety net, not a guarantee: always review datasets
    before publishing them.
    """
    if not text:
        return text

    text = _PRIVATE_KEY_RE.sub("-----BEGIN PRIVATE KEY-----\n" + REDACTED + "\n-----END PRIVATE KEY-----", text)
    text = _URL_CREDENTIALS_RE.sub(
        lambda m: f"{m.group('scheme')}{REDACTED}:{REDACTED}@", text
    )
    for pattern in _TOKEN_PATTERNS:
        text = pattern.sub(REDACTED, text)
    text = _BEARER_RE.sub("Bearer " + REDACTED, text)
    text = _ASSIGNMENT_RE.sub(_redact_assignment, text)
    return text


# ---------------------------------------------------------------------------
# Prompt wrapper hardening
# ---------------------------------------------------------------------------

_INVISIBLE_RE = re.compile("[\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff]")
_SOURCE_TAG_RE = re.compile(r"<\s*(/?)\s*source_file", re.IGNORECASE)


def strip_invisible(text: str) -> str:
    """Remove zero-width and bidirectional control characters."""
    return _INVISIBLE_RE.sub("", text)


def sanitize_for_prompt(text: str) -> str:
    """Neutralize untrusted file content before embedding it in a prompt.

    Zero-width characters are removed and any ``<source_file>`` / ``</source_file>``
    tag is rewritten so the content cannot close the delimiter that wraps it.
    """
    text = strip_invisible(text)
    return _SOURCE_TAG_RE.sub(lambda m: f"&lt;{m.group(1)}source_file", text)
