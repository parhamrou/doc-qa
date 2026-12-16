"""Chat model adapter for Anthropic's Messages API."""

import collections.abc
import time
import typing

from anthropic import Anthropic

from docqa.llm import base

_DEFAULT_MAX_OUTPUT_TOKENS = 1024
_DEFAULT_TIMEOUT_SECONDS = 60.0


def _split_system(
    messages: collections.abc.Sequence[base.ChatMessage],
) -> tuple[str, list[dict[str, str]]]:
    system_parts: list[str] = []
    chat_messages: list[dict[str, str]] = []
    for message in messages:
        if message.role == "system":
            system_parts.append(message.content)
        else:
            chat_messages.append({"role": message.role, "content": message.content})
    return "\n\n".join(system_parts), chat_messages


def _extract_text(response: typing.Any) -> str:
    return "".join(block.text for block in response.content if getattr(block, "type", None) == "text")


class AnthropicChatModel:
    """Thin adapter over the Anthropic SDK exposing the same interface as the OpenAI-compatible adapter."""

    def __init__(
        self,
        model: str,
        api_key: str,
        timeout_seconds: float = _DEFAULT_TIMEOUT_SECONDS,
        client: typing.Any | None = None,
    ) -> None:
        self.provider = "anthropic"
        self.model = model
        self._client = client if client is not None else Anthropic(api_key=api_key, timeout=timeout_seconds)

    def complete(
        self,
        messages: collections.abc.Sequence[base.ChatMessage],
        max_output_tokens: int | None = None,
        temperature: float | None = None,
    ) -> base.Completion:
        system, chat_messages = _split_system(messages)
        request: dict[str, typing.Any] = {
            "model": self.model,
            "max_tokens": max_output_tokens if max_output_tokens is not None else _DEFAULT_MAX_OUTPUT_TOKENS,
            "system": system,
            "messages": chat_messages,
        }
        if temperature is not None:
            request["temperature"] = temperature
        started = time.perf_counter()
        response = self._client.messages.create(**request)
        latency = time.perf_counter() - started
        usage = getattr(response, "usage", None)
        return base.Completion(
            text=_extract_text(response),
            input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
            model=self.model,
            latency_seconds=latency,
        )
