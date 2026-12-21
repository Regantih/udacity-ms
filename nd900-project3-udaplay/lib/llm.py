from typing import List, Optional, Dict, Any
from pydantic import BaseModel
import os
from dotenv import load_dotenv
from openai import OpenAI
from lib.messages import (
    AnyMessage,
    TokenUsage,
    AIMessage,
    BaseMessage,
    UserMessage,
)
from lib.tooling import Tool


VOCAREUM_BASE_URL = "https://openai.vocareum.com/v1"
DEFAULT_MODEL = "gpt-4o-mini"  # Vocareum rejects gpt-3.5-turbo


class LLM:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        temperature: float = 0.0,
        tools: Optional[List[Tool]] = None,
        api_key: Optional[str] = None
    ):
        self.model = model
        self.temperature = temperature
        # self.client = OpenAI(api_key=api_key) if api_key else OpenAI()
        # Vocareum (Udacity workspace) keys start with "voc-" and only work against
        # https://openai.vocareum.com/v1, so honour OPENAI_BASE_URL and default to it.
        self.base_url = os.getenv("OPENAI_BASE_URL") or VOCAREUM_BASE_URL
        self.client = OpenAI(
            api_key=api_key or os.getenv("OPENAI_API_KEY") or "missing-openai-api-key",
            base_url=self.base_url,
        )
        self.tools: Dict[str, Tool] = {
            tool.name: tool for tool in (tools or [])
        }

    def register_tool(self, tool: Tool):
        self.tools[tool.name] = tool

    def _build_payload(self, messages: List[BaseMessage]) -> Dict[str, Any]:
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [m.dict() for m in messages],
        }

        if self.tools:
            payload["tools"] = [tool.dict() for tool in self.tools.values()]
            payload["tool_choice"] = "auto"

        return payload

    def _convert_input(self, input: Any) -> List[BaseMessage]:
        if isinstance(input, str):
            return [UserMessage(content=input)]
        elif isinstance(input, BaseMessage):
            return [input]
        elif isinstance(input, list) and all(isinstance(m, BaseMessage) for m in input):
            return input
        else:
            raise ValueError(f"Invalid input type {type(input)}.")

    def invoke(self, 
               input: str | BaseMessage | List[BaseMessage],
               response_format: BaseModel = None,) -> AIMessage:
        messages = self._convert_input(input)
        payload = self._build_payload(messages)
        if response_format:
            # Structured outputs: parse the reply straight into the Pydantic model.
            response = (self.client.chat.completions.parse if hasattr(self.client.chat.completions, 'parse') else self.client.beta.chat.completions.parse)(
                **payload, response_format=response_format
            )
        else:
            response = self.client.chat.completions.create(**payload)
        choice = response.choices[0]
        message = choice.message

        token_usage = None
        if response.usage:
            token_usage = TokenUsage(
                prompt_tokens=response.usage.prompt_tokens,
                completion_tokens=response.usage.completion_tokens,
                total_tokens=response.usage.total_tokens
            )

        ai_message = AIMessage(
            content=message.content,
            tool_calls=message.tool_calls,
            token_usage=token_usage
        )
        # When a response_format was requested, keep the parsed Pydantic object too.
        if response_format is not None:
            ai_message_parsed = getattr(message, "parsed", None)
            object.__setattr__(ai_message, "_parsed", ai_message_parsed)
        return ai_message

    def invoke_structured(self, input, response_format):
        """Call the LLM and return an instance of ``response_format`` (a Pydantic model).

        Uses the structured-output parser when available and falls back to validating
        the raw JSON content, so callers always receive a typed object.
        """
        ai_message = self.invoke(input, response_format=response_format)
        parsed = getattr(ai_message, "_parsed", None)
        if isinstance(parsed, response_format):
            return parsed
        content = (ai_message.content or "").strip()
        if content.startswith("```"):
            content = content.strip("`")
            if content.lower().startswith("json"):
                content = content[4:]
        return response_format.model_validate_json(content)
