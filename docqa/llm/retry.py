"""Retry wrapper for transient provider errors (rate limits, 5xx, timeouts)."""

import collections.abc
import time

from docqa.llm import base

_RETRYABLE_STATUS_CODES = {408, 409, 425, 429, 500, 502, 503, 504}
_RETRYABLE_NAME_PARTS = ("Timeout", "ConnectionError", "RateLimit", "InternalServerError")


def _is_retryable(error: Exception) -> bool:
    status_code = getattr(error, "status_code", None)
    if status_code in _RETRYABLE_STATUS_CODES:
        return True
    name = type(error).__name__
    return any(part in name for part in _RETRYABLE_NAME_PARTS)


class RetryingChatModel:
    """Wraps a ChatModel and retries transient failures with exponential backoff."""

    def __init__(
        self,
        inner: base.ChatModel,
        max_attempts: int = 5,
        base_delay_seconds: float = 5.0,
        sleep: collections.abc.Callable[[float], None] = time.sleep,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if base_delay_seconds < 0:
            raise ValueError("base_delay_seconds must not be negative")
        self.provider = inner.provider
        self.model = inner.model
        self._inner = inner
        self._max_attempts = max_attempts
        self._base_delay_seconds = base_delay_seconds
        self._sleep = sleep

    def complete(
        self,
        messages: collections.abc.Sequence[base.ChatMessage],
        max_output_tokens: int | None = None,
        temperature: float | None = None,
    ) -> base.Completion:
        for attempt in range(1, self._max_attempts + 1):
            try:
                return self._inner.complete(
                    messages,
                    max_output_tokens=max_output_tokens,
                    temperature=temperature,
                )
            except Exception as error:
                if attempt == self._max_attempts or not _is_retryable(error):
                    raise
                self._sleep(self._base_delay_seconds * 2 ** (attempt - 1))
        raise AssertionError("unreachable")
