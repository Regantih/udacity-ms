"""Shared OpenAI configuration helpers (API key + base URL handling).

Why this module exists
----------------------
* Udacity/Vocareum workspaces hand out budgeted keys that start with `voc-` and must
  be sent to `https://openai.vocareum.com/v1` instead of `api.openai.com`.
* Standard OpenAI keys need no custom base URL.
* The `OPENAI_BASE_URL` environment variable always wins when it is set
  (also accepts the legacy `OPENAI_API_BASE`), so any OpenAI-compatible endpoint works.

Security rule for the whole project: an API key is NEVER hard-coded, printed or logged.
Use `safe_error` / `redact` before showing any exception text, and call
`install_log_redaction` once so that even accidental log lines are masked.
"""

import logging
import os
import re
from typing import Any, Dict, Optional

VOCAREUM_BASE_URL = "https://openai.vocareum.com/v1"
VOCAREUM_KEY_PREFIX = "voc-"

# Environment variables that may hold the key (first non-empty wins)
API_KEY_ENV_VARS = ("OPENAI_API_KEY", "CHROMA_OPENAI_API_KEY")
BASE_URL_ENV_VARS = ("OPENAI_BASE_URL", "OPENAI_API_BASE")

DEFAULT_CHAT_MODEL = "gpt-4.1-mini"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"

# Matches typical key shapes (sk-..., sk-proj-..., voc-...) so they can be masked in text
_KEY_PATTERN = re.compile(r"\b(?:sk|voc)-[A-Za-z0-9_\-]{8,}")


def resolve_api_key(api_key: Optional[str] = None) -> Optional[str]:
    """Return the API key to use: explicit argument first, then the environment."""
    if api_key and str(api_key).strip():
        return str(api_key).strip()
    for name in API_KEY_ENV_VARS:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return None


def resolve_base_url(api_key: Optional[str] = None) -> Optional[str]:
    """Return the OpenAI-compatible base URL, or None for the standard OpenAI endpoint.

    Order: OPENAI_BASE_URL / OPENAI_API_BASE env var, then the Vocareum URL when the
    key starts with `voc-`, otherwise None (standard OpenAI).
    """
    for name in BASE_URL_ENV_VARS:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    key = resolve_api_key(api_key)
    if key and key.startswith(VOCAREUM_KEY_PREFIX):
        return VOCAREUM_BASE_URL
    return None


def client_kwargs(api_key: Optional[str] = None) -> Dict[str, Any]:
    """Keyword arguments accepted by `openai.OpenAI`, `ChatOpenAI` and `OpenAIEmbeddings`."""
    key = resolve_api_key(api_key)
    if not key:
        raise ValueError(
            "No OpenAI API key found. Pass one explicitly or set the OPENAI_API_KEY environment variable."
        )
    kwargs: Dict[str, Any] = {"api_key": key}
    base_url = resolve_base_url(key)
    if base_url:
        kwargs["base_url"] = base_url
    return kwargs


def create_openai_client(api_key: Optional[str] = None, **extra):
    """Create an `openai.OpenAI` client that works with Vocareum and standard keys."""
    from openai import OpenAI

    return OpenAI(**client_kwargs(api_key), **extra)


def redact(text: Any, *extra_secrets: Optional[str]) -> str:
    """Mask anything that looks like an API key (and the configured keys) in `text`."""
    out = str(text)
    secrets = [resolve_api_key(), *extra_secrets]
    for secret in secrets:
        if secret and len(secret) >= 8:
            out = out.replace(secret, "[REDACTED]")
    return _KEY_PATTERN.sub("[REDACTED]", out)


def safe_error(error: BaseException, *extra_secrets: Optional[str]) -> str:
    """Return `ErrorType: message` with any API key masked - safe to log or show in a UI."""
    return redact("{}: {}".format(type(error).__name__, error), *extra_secrets)


class SecretRedactingFilter(logging.Filter):
    """Logging filter that masks API keys in every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # pragma: no cover - malformed log call
            return True
        cleaned = redact(message)
        if cleaned != message:
            record.msg = cleaned
            record.args = ()
        return True


def install_log_redaction() -> None:
    """Attach the redacting filter to every handler of the root logger (idempotent)."""
    root = logging.getLogger()
    for handler in root.handlers:
        if not any(isinstance(f, SecretRedactingFilter) for f in handler.filters):
            handler.addFilter(SecretRedactingFilter())
