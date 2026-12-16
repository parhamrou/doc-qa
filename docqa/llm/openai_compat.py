"""Chat model adapter for OpenAI-compatible APIs (OpenAI, Gemini, Groq, OpenRouter)."""

import collections.abc
import time
import typing

from openai import OpenAI

from docqa.llm import base

_DEFAULT_TIMEOUT_SECONDS = 60.0


class OpenAICompatibleChatModel:
    """Thin adapter over the OpenAI SDK with a configurable base URL and model."""

    def __init__(
        self,
        provider: str,
        model: str,
        api_key: str,
        base_url: str | None = None,
        timeout_seconds: float = _DEFAULT_TIMEOUT_SECONDS,
        client: typing.Any | None = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self.base_url = base_url
        if client is not None:
            self._client = client
        else:
            kwargs: dict[str, typing.Any] = {"api_key": api_key, "timeout": timeout_seconds}
            if base_url is not None:
                kwargs["base_url"] = base_url
            self._client = OpenAI(**kwargs)

    def complete(
        self,
        messages: collections.abc.Sequence[base.ChatMessage],
        max_output_tokens: int | None = None,
        temperature: float | None = None,
    ) -> base.Completion:
        request: dict[str, typing.Any] = {
            "model": self.model,
            "messages": [{"role": message.role, "content": message.content} for message in messages],
        }
        if max_output_tokens is not None:
            request["max_tokens"] = max_output_tokens
        if temperature is not None:
            request["temperature"] = temperature
        started = time.perf_counter()
        response = self._client.chat.completions.create(**request)
        latency = time.perf_counter() - started
        usage = getattr(response, "usage", None)
        return base.Completion(
            text=response.choices[0].message.content or "",
            input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            model=self.model,
            latency_seconds=latency,
        )
