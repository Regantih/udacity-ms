# Configuration for API keys and settings.
#
# SECURITY: never hardcode an API key in this file. Set it in your shell instead:
#
#   export OPENAI_API_KEY="sk-..."                 # a normal OpenAI key, or
#   export OPENAI_API_KEY="voc-..."                # a Udacity/Vocareum key
#   export OPENAI_API_BASE="https://openai.vocareum.com/v1"   # optional (auto for voc- keys)
#   export OPENAI_MODEL="gpt-4o-mini"              # optional (this is the default)
#
# Keys starting with "voc-" are Vocareum keys and are automatically routed to
# https://openai.vocareum.com/v1 unless OPENAI_API_BASE says otherwise.

import os

PLACEHOLDER_KEYS = {"", "your_openai_api_key_here", "your_anthropic_api_key_here"}
VOCAREUM_BASE_URL = "https://openai.vocareum.com/v1"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"


class Config:
    # OpenAI API Configuration (read from the environment - never hardcode a key here)
    OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
    OPENAI_API_BASE = os.environ.get("OPENAI_API_BASE", "")
    OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "")

    # Financial Data APIs - Optional
    # These are left here to show other APIs that can be used in the future.
    ALPHA_VANTAGE_API_KEY = os.environ.get("ALPHA_VANTAGE_API_KEY", "")
    QUANDL_API_KEY = os.environ.get("QUANDL_API_KEY", "")

    # News and Sentiment APIs - Optional
    # Tavily is a great way to use a news API for better sentiment analysis.
    TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY", "")

    # Database Configuration (optional; the app uses CSV storage by default)
    DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://localhost/trading_db")

    # Application Settings
    DEFAULT_SYMBOL = "AAPL"
    CACHE_TIMEOUT_HOURS = 12

    # AI Model Settings
    DEFAULT_AI_MODEL = DEFAULT_OPENAI_MODEL
    USE_OPENAI = True

    # ---- Resolved settings (re-read the environment each call so tests / UI can change them) ----
    @classmethod
    def get_openai_api_key(cls) -> str:
        """Return the OpenAI/Vocareum key from the environment ('' if not configured)."""
        key = (os.environ.get("OPENAI_API_KEY") or cls.OPENAI_API_KEY or "").strip()
        return "" if key in PLACEHOLDER_KEYS else key

    @classmethod
    def has_openai_key(cls) -> bool:
        return bool(cls.get_openai_api_key())

    @classmethod
    def get_openai_base_url(cls):
        """OPENAI_API_BASE wins; otherwise voc- keys use Vocareum; otherwise None (OpenAI default)."""
        explicit = (os.environ.get("OPENAI_API_BASE") or cls.OPENAI_API_BASE or "").strip()
        if explicit:
            return explicit
        if cls.get_openai_api_key().startswith("voc-"):
            return VOCAREUM_BASE_URL
        return None

    @classmethod
    def get_model_name(cls) -> str:
        """OPENAI_MODEL from the environment, defaulting to gpt-4o-mini."""
        return (os.environ.get("OPENAI_MODEL") or cls.OPENAI_MODEL or DEFAULT_OPENAI_MODEL).strip()
