"""Answers questions with citations using retrieved chunks and a swappable chat model."""

import collections.abc
import dataclasses
import re
import time

from docqa.answering import prompt, retrieve
from docqa.index import store
from docqa.ingest.chunk import count_tokens
from docqa.llm import base

_BRACKET_PATTERN = re.compile(r"\[([^\[\]\n]+)\]")
_CITATION_ITEM = re.compile(
    r"(?:(?P<source>[^,;\[\]\n]+?)\s*,\s*)?(?:p\.|page)\s*(?P<page>\d+)",
    re.IGNORECASE,
)
DEFAULT_DISTANCE_THRESHOLD = 0.35


@dataclasses.dataclass(frozen=True)
class Citation:
    """A source file name and 1-based page number cited in an answer."""

    source: str
    page: int


@dataclasses.dataclass(frozen=True)
class AnswerResult:
    """The grounded answer with citations, retrieved chunks, usage and latency."""

    answer: str
    citations: list[Citation]
    invalid_citations: list[Citation]
    retrieved: list[store.SearchResult]
    used: list[store.SearchResult]
    model: str
    input_tokens: int
    output_tokens: int
    llm_latency_seconds: float
    total_latency_seconds: float
    cost_usd: float
    refused: bool
    refusal_reason: str | None


def parse_citations(text: str) -> list[Citation]:
    """Extracts unique `[file, p. N]` citations, including multi-citation brackets, in first-seen order."""
    citations: list[Citation] = []
    seen: set[tuple[str, int]] = set()
    for bracket in _BRACKET_PATTERN.finditer(text):
        current_source: str | None = None
        for match in _CITATION_ITEM.finditer(bracket.group(1)):
            source = match.group("source")
            if source:
                current_source = source.strip()
            if not current_source:
                continue
            key = (current_source, int(match.group("page")))
            if key not in seen:
                seen.add(key)
                citations.append(Citation(source=key[0], page=key[1]))
    return citations


def validate_citations(
    citations: collections.abc.Sequence[Citation],
    chunks: collections.abc.Sequence[store.SearchResult],
) -> tuple[list[Citation], list[Citation]]:
    """Splits citations into those backed by a used chunk and those not found among them."""
    available = {(chunk.source, chunk.page) for chunk in chunks}
    valid: list[Citation] = []
    invalid: list[Citation] = []
    for citation in citations:
        if (citation.source, citation.page) in available:
            valid.append(citation)
        else:
            invalid.append(citation)
    return valid, invalid


def estimate_cost_usd(
    input_tokens: int,
    output_tokens: int,
    input_price_per_million_usd: float,
    output_price_per_million_usd: float,
) -> float:
    """Computes token-based cost in USD; zero prices give zero cost (e.g. a free tier)."""
    return (input_tokens * input_price_per_million_usd + output_tokens * output_price_per_million_usd) / 1_000_000


def _refusal_result(
    model: str,
    retrieved: list[store.SearchResult],
    reason: str,
    started: float,
) -> AnswerResult:
    return AnswerResult(
        answer=prompt.REFUSAL,
        citations=[],
        invalid_citations=[],
        retrieved=retrieved,
        used=[],
        model=model,
        input_tokens=0,
        output_tokens=0,
        llm_latency_seconds=0.0,
        total_latency_seconds=time.perf_counter() - started,
        cost_usd=0.0,
        refused=True,
        refusal_reason=reason,
    )


class Answerer:
    """Retrieves chunks, gates on retrieval distance, asks the model to answer from them, validates citations."""

    def __init__(
        self,
        retriever: retrieve.Retriever,
        chat_model: base.ChatModel,
        k: int = 4,
        max_context_tokens: int = 2000,
        max_output_tokens: int | None = None,
        distance_threshold: float = DEFAULT_DISTANCE_THRESHOLD,
        input_price_per_million_usd: float = 0.0,
        output_price_per_million_usd: float = 0.0,
        token_count: collections.abc.Callable[[str], int] = count_tokens,
    ) -> None:
        if distance_threshold < 0:
            raise ValueError("distance_threshold must not be negative")
        self._retriever = retriever
        self._chat_model = chat_model
        self._k = k
        self._max_context_tokens = max_context_tokens
        self._max_output_tokens = max_output_tokens
        self._distance_threshold = distance_threshold
        self._input_price = input_price_per_million_usd
        self._output_price = output_price_per_million_usd
        self._token_count = token_count

    def answer(self, question: str, source: str | None = None) -> AnswerResult:
        """Answers `question`, refusing without an LLM call when retrieval evidence is too weak."""
        started = time.perf_counter()
        results = self._retriever.retrieve(question, k=self._k, source=source)
        if not results:
            return _refusal_result(self._chat_model.model, results, "no_context", started)
        if results[0].distance > self._distance_threshold:
            return _refusal_result(self._chat_model.model, results, "distance_threshold", started)
        used = prompt.select_chunks(results, self._max_context_tokens, self._token_count)
        if not used:
            return _refusal_result(self._chat_model.model, results, "no_context", started)
        messages = prompt.build_prompt(
            question,
            used,
            max_context_tokens=self._max_context_tokens,
            token_count=self._token_count,
        )
        completion = self._chat_model.complete(messages, max_output_tokens=self._max_output_tokens)
        citations = parse_citations(completion.text)
        valid, invalid = validate_citations(citations, used)
        return AnswerResult(
            answer=completion.text,
            citations=valid,
            invalid_citations=invalid,
            retrieved=results,
            used=used,
            model=completion.model,
            input_tokens=completion.input_tokens,
            output_tokens=completion.output_tokens,
            llm_latency_seconds=completion.latency_seconds,
            total_latency_seconds=time.perf_counter() - started,
            cost_usd=estimate_cost_usd(
                completion.input_tokens,
                completion.output_tokens,
                self._input_price,
                self._output_price,
            ),
            refused=False,
            refusal_reason=None,
        )
