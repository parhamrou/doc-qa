"""Provider-neutral chat model interface used by the answering pipeline."""

import collections.abc
import dataclasses
import typing


@dataclasses.dataclass(frozen=True)
class ChatMessage:
    """One message in a chat completion request."""

    role: str
    content: str


@dataclasses.dataclass(frozen=True)
class Completion:
    """Text returned by a chat model plus the usage and latency that cost logging needs."""

    text: str
    input_tokens: int
    output_tokens: int
    model: str
    latency_seconds: float


class ChatModel(typing.Protocol):
    """Interface the pipeline depends on; adapters hide the provider."""

    provider: str
    model: str

    def complete(
        self,
        messages: collections.abc.Sequence[ChatMessage],
        max_output_tokens: int | None = None,
        temperature: float | None = None,
    ) -> Completion: ...
