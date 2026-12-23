"""LLM client: turns retrieved NASA context + chat history into a grounded answer."""

import logging
from typing import Dict, List, Optional

from openai import OpenAI

import openai_config

logger = logging.getLogger(__name__)

DEFAULT_MODEL = openai_config.DEFAULT_CHAT_MODEL
MAX_HISTORY_MESSAGES = 10  # keep the prompt small: only the most recent turns are sent

SYSTEM_PROMPT = """You are a NASA mission expert and historian who answers questions about the Apollo 11, Apollo 13 and Space Shuttle Challenger (STS-51L) missions.

How to answer:
1. Use ONLY the facts in the "Retrieved context" section (mission transcripts, flight plans and technical reports) as your source of truth.
2. Cite the sources you used inline, for example [Source 1] or [Source 2, Source 3], matching the numbered source headers in the context.
3. If the context does not contain the answer, say clearly that the provided documents do not cover it instead of guessing or inventing details. You may add a short, clearly labelled note ("General background, not from the documents: ...") when it helps.
4. If the sources disagree or the evidence is partial, point that out.
5. Be accurate with names, dates, times, mission elapsed times and numbers. Quote short snippets of transcript dialogue when they help.
6. Keep the answer clear and well organised (short paragraphs or bullet points) and use the earlier conversation to resolve follow-up questions such as "what happened next?".
"""

NO_CONTEXT_NOTE = (
    "Retrieved context: (no relevant documents were found for this question). "
    "Tell the user the NASA documents did not return anything relevant instead of guessing."
)


def build_messages(user_message: str, context: str,
                   conversation_history: Optional[List[Dict]] = None,
                   max_history_messages: int = MAX_HISTORY_MESSAGES) -> List[Dict[str, str]]:
    """Assemble the chat-completion message list: system prompt, context, history, question."""
    messages: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Put the retrieved context in its own system message so it is clearly separated from the question
    if context and context.strip():
        messages.append({"role": "system", "content": "Retrieved context:\n" + context.strip()})
    else:
        messages.append({"role": "system", "content": NO_CONTEXT_NOTE})

    # Add chat history (only well-formed user/assistant turns; extra keys such as "sources" are dropped)
    history = []
    for item in conversation_history or []:
        if not isinstance(item, dict):
            continue
        role, content = item.get("role"), item.get("content")
        if role in ("user", "assistant") and isinstance(content, str) and content.strip():
            history.append({"role": role, "content": content})
    messages.extend(history[-max_history_messages:])

    messages.append({"role": "user", "content": user_message.strip()})
    return messages


def generate_response(openai_key: str, user_message: str, context: str,
                      conversation_history: List[Dict], model: str = "gpt-4.1-mini") -> str:
    """Generate response using OpenAI with context"""
    if not isinstance(user_message, str) or not user_message.strip():
        return "Please enter a question about the Apollo 11, Apollo 13 or Challenger missions."

    # Define system prompt + set context + add chat history
    messages = build_messages(user_message, context, conversation_history)

    try:
        # Create OpenAI client (Vocareum base URL is chosen automatically for voc- keys)
        client = openai_config.create_openai_client(openai_key)

        # Send request to OpenAI
        request = dict(model=model or DEFAULT_MODEL, messages=messages, temperature=0.2, max_tokens=800)
        try:
            response = client.chat.completions.create(**request)
        except Exception as first_error:
            # Some newer models reject max_tokens / temperature; retry once with defaults
            text = str(first_error).lower()
            if "max_tokens" in text or "temperature" in text or "unsupported" in text:
                request.pop("max_tokens", None)
                request.pop("temperature", None)
                response = client.chat.completions.create(**request)
            else:
                raise

        # Return response
        answer = response.choices[0].message.content if response.choices else None
        if not answer or not answer.strip():
            return "The model returned an empty response. Please try rephrasing your question."
        return answer.strip()
    except ValueError:
        raise  # missing API key: the message contains no secret
    except Exception as error:
        message = openai_config.safe_error(error, openai_key)
        logger.error("LLM request failed: %s", message)
        raise RuntimeError(message) from None
