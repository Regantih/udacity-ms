"""
fintool_config.py - Shared configuration & resilience helpers for the FinTool Analyst

Centralises everything that the three helper modules (document_tools, function_tools,
agent_coordinator) need to agree on so that the Vocareum setup is identical everywhere:

* resolve_api_base()      - OpenAI-compatible endpoint (OPENAI_API_BASE, else Vocareum)
* get_llm_model()         - chat model (default gpt-4o-mini, override with LLM_MODEL)
* get_embedding_model()   - embedding model (default text-embedding-ada-002)
* TTLCache                - tiny in-memory cache (used for market data)
* CircuitBreaker          - stops hammering an external API after repeated failures
* retry_call()            - retry with exponential back-off

No API key is ever stored, logged or printed here: the key is only read by the OpenAI
client from the OPENAI_API_KEY environment variable (a .env file is loaded by the
helper modules via python-dotenv; .env is git-ignored).
"""

import logging
import os
import time
from typing import Any, Callable, Dict, Optional, Tuple, Type

logger = logging.getLogger(__name__)

# Udacity's Vocareum proxy for OpenAI (used by "voc-..." API keys)
VOCAREUM_API_BASE = "https://openai.vocareum.com/v1"

# Default models.  Both can be overridden through the environment
# (e.g. LLM_MODEL=<other model>) without touching the code.  gpt-4o-mini is used
# because Udacity's Vocareum proxy rejects gpt-3.5-turbo for current keys.
DEFAULT_LLM_MODEL = "gpt-4o-mini"
DEFAULT_EMBEDDING_MODEL = "text-embedding-ada-002"


def resolve_api_base() -> Optional[str]:
    """Return the OpenAI-compatible base URL to pass as api_base.

    Resolution order:
      1. OPENAI_API_BASE environment variable (explicit override)
      2. Vocareum endpoint (https://openai.vocareum.com/v1) - the default, and the
         only correct choice for Udacity "voc-..." keys
      3. None (= official OpenAI endpoint) when a regular "sk-" key is configured
         and no override is given, so the code also works outside Udacity.
    """
    explicit = os.getenv("OPENAI_API_BASE")
    if explicit:
        return explicit
    api_key = os.getenv("OPENAI_API_KEY", "")
    if api_key.startswith("sk-"):
        return None
    return VOCAREUM_API_BASE


def get_llm_model() -> str:
    """Chat model name (default gpt-4o-mini; override with LLM_MODEL / OPENAI_MODEL)."""
    return os.getenv("LLM_MODEL") or os.getenv("OPENAI_MODEL") or DEFAULT_LLM_MODEL


def get_embedding_model() -> str:
    """Embedding model name (rubric default text-embedding-ada-002; override with EMBEDDING_MODEL)."""
    return os.getenv("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL


class TTLCache:
    """Minimal time-based cache: set() stores a value, get() returns it until it expires."""

    def __init__(self, ttl_seconds: float = 60.0):
        self.ttl = ttl_seconds
        self._store: Dict[Any, Tuple[float, Any]] = {}

    def get(self, key: Any) -> Any:
        """Return the cached value for key, or None if missing/expired."""
        item = self._store.get(key)
        if item is None:
            return None
        stamp, value = item
        if time.time() - stamp > self.ttl:
            self._store.pop(key, None)
            return None
        return value

    def set(self, key: Any, value: Any) -> None:
        """Store value under key with the current timestamp."""
        self._store[key] = (time.time(), value)

    def clear(self) -> None:
        """Drop every cached entry."""
        self._store.clear()


class CircuitBreaker:
    """Open the circuit after failure_threshold consecutive failures for reset_seconds.

    While open, allow() returns False so callers can use their fallback immediately
    instead of waiting for another timeout.
    """

    def __init__(self, failure_threshold: int = 3, reset_seconds: float = 60.0):
        self.failure_threshold = failure_threshold
        self.reset_seconds = reset_seconds
        self.failures = 0
        self.opened_at: Optional[float] = None

    @property
    def is_open(self) -> bool:
        """True while the circuit is open (calls should be skipped)."""
        if self.opened_at is None:
            return False
        if time.time() - self.opened_at >= self.reset_seconds:
            # half-open: give the API another chance
            self.opened_at = None
            self.failures = 0
            return False
        return True

    def allow(self) -> bool:
        """True if a call to the protected API may be attempted now."""
        return not self.is_open

    def record_success(self) -> None:
        """Reset the failure counter and close the circuit."""
        self.failures = 0
        self.opened_at = None

    def record_failure(self) -> None:
        """Count a failure; open the circuit when the threshold is reached."""
        self.failures += 1
        if self.failures >= self.failure_threshold:
            self.opened_at = time.time()
            logger.warning("Circuit breaker opened after %d consecutive failures", self.failures)


def retry_call(func: Callable[[], Any], attempts: int = 3, base_delay: float = 0.5,
               exceptions: Tuple[Type[BaseException], ...] = (Exception,)) -> Any:
    """Call func up to attempts times with exponential back-off; re-raise the last error."""
    last_error: Optional[BaseException] = None
    for attempt in range(attempts):
        try:
            return func()
        except exceptions as exc:
            last_error = exc
            if attempt < attempts - 1:
                time.sleep(base_delay * (2 ** attempt))
    assert last_error is not None
    raise last_error
