"""Shared retrieval types: one higher-is-better hit and the retriever interface."""

import dataclasses
import typing


@dataclasses.dataclass(frozen=True)
class RetrievalHit:
    """One ranked chunk; higher `score` means more relevant for that retriever.

    `gate_score` optionally carries a separate refusal-gate confidence when the ranking score is not
    comparable across queries (e.g. RRF sums); `confidence` exposes the value the gate compares.
    """

    source: str
    page: int
    index: int
    text: str
    score: float
    gate_score: float | None = None

    @property
    def key(self) -> tuple[str, int, int]:
        """Stable identity of the chunk across ranked lists."""
        return (self.source, self.page, self.index)

    @property
    def confidence(self) -> float:
        """Higher-is-better score used by the refusal gate."""
        return self.score if self.gate_score is None else self.gate_score


class Retriever(typing.Protocol):
    """Retrievers rank chunks for a question with higher-is-better scores."""

    def retrieve(self, question: str, k: int = 4, source: str | None = None) -> list[RetrievalHit]: ...
