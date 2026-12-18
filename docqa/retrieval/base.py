"""Shared result type for dense, lexical, fused and reranked retrieval."""

import dataclasses


@dataclasses.dataclass(frozen=True)
class RetrievalHit:
    """One ranked chunk; higher `score` means more relevant for that retriever."""

    source: str
    page: int
    index: int
    text: str
    score: float

    @property
    def key(self) -> tuple[str, int, int]:
        """Stable identity of the chunk across ranked lists."""
        return (self.source, self.page, self.index)
