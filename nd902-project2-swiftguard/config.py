"""
Configuration settings for the SWIFT processing system.

Secrets are never stored on the class: the OpenAI key is read from the
``OPENAI_API_KEY`` environment variable at call time and is never printed or
returned by :meth:`Config.get_all_settings`.

Environment variables
---------------------
OPENAI_API_KEY      API key. When unset the system falls back to a local mock LLM.
OPENAI_API_BASE     Optional base URL (``OPENAI_BASE_URL`` is also honoured).
                    Defaults to the Vocareum proxy when the key starts with ``voc-``.
OPENAI_MODEL        Model name (default: ``gpt-4o-mini``; ``gpt-4o`` also works).
SWIFT_USE_MOCK_LLM  Set to 1/true to force the local mock LLM even if a key exists.
SWIFT_RANDOM_SEED   Optional integer seed for reproducible demo data.
SWIFT_OUTPUT_DIR    Directory for generated reports (default: ``./output``).
"""

import os
from typing import Any, Dict, Optional

_TRUTHY = {"1", "true", "yes", "on"}


def _env_int(name: str) -> Optional[int]:
    """Return an integer environment variable or None if unset/invalid."""
    value = os.environ.get(name, "").strip()
    try:
        return int(value) if value else None
    except ValueError:
        return None


class Config:
    """Configuration class for the SWIFT processing system"""

    # System settings
    MESSAGE_COUNT = 10
    BANK_COUNT = 5

    # Processing settings
    MAX_WORKERS = 8
    BATCH_SIZE = 50

    # LLM settings
    DEFAULT_MODEL = "gpt-4o-mini"
    VOCAREUM_BASE_URL = "https://openai.vocareum.com/v1"
    LLM_MAX_RETRIES = 3          # attempts per LLM call before giving up
    LLM_RETRY_BACKOFF = 1.0      # seconds, doubled after each failed attempt
    LLM_TIMEOUT = 90.0           # seconds per request

    # Demo data settings (simulate dirty upstream data so every pattern has work)
    MALFORMED_RATIO = 0.3        # share of messages given SWIFT format errors
    SUSPICIOUS_COUNT = 2         # number of obviously suspicious messages injected
    RANDOM_SEED = _env_int("SWIFT_RANDOM_SEED")

    # Reporting settings
    HIGH_VALUE_THRESHOLD = 50000.0
    OUTPUT_DIR = os.environ.get("SWIFT_OUTPUT_DIR") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "output"
    )

    # ------------------------------------------------------------------
    # LLM access helpers (read the environment at call time)
    # ------------------------------------------------------------------
    @staticmethod
    def get_openai_api_key() -> Optional[str]:
        """Return the OpenAI / Vocareum API key from the environment (or None)."""
        key = os.environ.get("OPENAI_API_KEY", "").strip()
        return key or None

    @classmethod
    def get_openai_base_url(cls) -> Optional[str]:
        """Return the API base URL: explicit env var, else Vocareum for `voc-` keys."""
        explicit = (
            os.environ.get("OPENAI_API_BASE", "").strip()
            or os.environ.get("OPENAI_BASE_URL", "").strip()
        )
        if explicit:
            return explicit
        key = cls.get_openai_api_key() or ""
        if key.startswith("voc-"):
            return cls.VOCAREUM_BASE_URL
        return None

    @classmethod
    def get_openai_model(cls) -> str:
        """Return the configured chat model name."""
        return os.environ.get("OPENAI_MODEL", "").strip() or cls.DEFAULT_MODEL

    @classmethod
    def use_mock_llm(cls) -> bool:
        """True when the local mock LLM should be used instead of a real API."""
        if os.environ.get("SWIFT_USE_MOCK_LLM", "").strip().lower() in _TRUTHY:
            return True
        return cls.get_openai_api_key() is None

    @classmethod
    def get_output_dir(cls) -> str:
        """Return the directory where reports are written."""
        return cls.OUTPUT_DIR

    @classmethod
    def get_all_settings(cls) -> Dict[str, Any]:
        """Get all configuration settings as a dictionary (never includes secrets)"""
        return {
            attr: getattr(cls, attr)
            for attr in dir(cls)
            if not attr.startswith('_') and not callable(getattr(cls, attr))
        }
