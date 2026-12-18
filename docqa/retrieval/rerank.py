"""Cross-encoder reranking of candidate chunks."""

import collections.abc
import dataclasses
import functools

from docqa.retrieval.base import RetrievalHit

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
Scorer = collections.abc.Callable[[str, collections.abc.Sequence[str]], collections.abc.Sequence[float]]


def _predict(
    model: object,
    question: str,
    texts: collections.abc.Sequence[str],
    batch_size: int,
) -> list[float]:
    pairs = [[question, text] for text in texts]
    scores = model.predict(pairs, batch_size=batch_size, show_progress_bar=False)  # type: ignore[attr-defined]
    return [float(score) for score in scores]


def _load_scorer(model_name: str, batch_size: int) -> Scorer:
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(model_name, device="cpu")
    return functools.partial(_predict, model, batch_size=batch_size)


class CrossEncoderReranker:
    """Scores `(question, chunk)` pairs together with a cross-encoder and reorders candidates."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        scorer: Scorer | None = None,
        batch_size: int = 32,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.model_name = model_name
        self._scorer = scorer if scorer is not None else _load_scorer(model_name, batch_size)

    def rerank(
        self,
        question: str,
        candidates: collections.abc.Sequence[RetrievalHit],
        top_k: int | None = None,
    ) -> list[RetrievalHit]:
        """Scores every candidate against the question and returns them by descending score."""
        if not question.strip():
            raise ValueError("question must not be empty")
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be positive")
        if not candidates:
            return []
        raw_scores = self._scorer(question, [hit.text for hit in candidates])
        scores = [float(score) for score in raw_scores]
        if len(scores) != len(candidates):
            raise ValueError("scorer must return one score per candidate")
        rescored = [dataclasses.replace(hit, score=score) for hit, score in zip(candidates, scores, strict=True)]
        ordered = sorted(rescored, key=lambda hit: hit.score, reverse=True)
        return ordered if top_k is None else ordered[:top_k]
