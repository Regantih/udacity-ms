"""
Shared OpenAI client factory and JSON chat helper.

Every agent obtains its client here so that API-key / base-URL / model handling
(including the Vocareum proxy used in Udacity workspaces) lives in one place.
When no ``OPENAI_API_KEY`` is set a deterministic local mock client is returned,
so the whole pipeline can run offline and in tests.
"""

import json
import logging
import time
from typing import Any, Dict, Optional

from config import Config

logger = logging.getLogger(__name__)
_mock_warning_logged = False


def create_openai_client() -> Any:
    """
    Build the chat-completions client.

    Returns a real ``openai.OpenAI`` client when a key is configured (using
    ``OPENAI_API_BASE`` or the Vocareum URL for ``voc-`` keys), otherwise a
    :class:`services.mock_openai.MockOpenAI` instance.
    """
    if Config.use_mock_llm():
        from services.mock_openai import MockOpenAI

        global _mock_warning_logged
        if not _mock_warning_logged:  # log once, not for every agent
            _mock_warning_logged = True
            logger.warning("OPENAI_API_KEY not set (or SWIFT_USE_MOCK_LLM=1): using local MOCK LLM")
        return MockOpenAI()

    from openai import OpenAI

    kwargs: Dict[str, Any] = {
        "api_key": Config.get_openai_api_key(),
        "timeout": Config.LLM_TIMEOUT,
    }
    base_url = Config.get_openai_base_url()
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)


def chat_json(
    client: Any,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.1,
    max_retries: Optional[int] = None,
    backoff: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Call the chat-completions API expecting a JSON object back.

    Retries with exponential backoff on API errors or unparseable output.

    Raises:
        RuntimeError: if every attempt failed (the last error is chained).
    """
    attempts = max(1, max_retries if max_retries is not None else Config.LLM_MAX_RETRIES)
    delay = Config.LLM_RETRY_BACKOFF if backoff is None else backoff
    last_error: Optional[Exception] = None

    for attempt in range(1, attempts + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
                temperature=temperature,
            )
            parsed = json.loads(response.choices[0].message.content or "{}")
            if not isinstance(parsed, dict):
                raise ValueError("LLM did not return a JSON object")
            return parsed
        except Exception as exc:  # noqa: BLE001 - retry on any API/parse failure
            last_error = exc
            logger.warning("LLM call failed (attempt %d/%d): %s", attempt, attempts, exc)
            if attempt < attempts and delay > 0:
                time.sleep(delay * (2 ** (attempt - 1)))

    raise RuntimeError(f"LLM call failed after {attempts} attempt(s): {last_error}") from last_error
