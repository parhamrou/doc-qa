"""Answers a question with citations: `python -m docqa.answering.ask --question="..."`."""

import os
import pathlib

import absl.app
import absl.flags
import absl.logging
from dotenv import load_dotenv

from docqa import config
from docqa.answering import answer, prompt, retrieve
from docqa.index import embedder, store
from docqa.llm import factory

question = absl.flags.DEFINE_string(name="question", default=None, help="Question to answer.")
k = absl.flags.DEFINE_integer(name="k", default=4, help="Chunks to retrieve.")
max_context_tokens = absl.flags.DEFINE_integer(
    name="max_context_tokens", default=2000, help="Token budget for the context block."
)
max_output_tokens = absl.flags.DEFINE_integer(
    name="max_output_tokens", default=512, help="Maximum tokens in the generated answer."
)
chroma_dir = absl.flags.DEFINE_string(name="chroma_dir", default="data/chroma", help="Persistent index directory.")
model = absl.flags.DEFINE_string(name="model", default=embedder.MODEL_NAME, help="Sentence-transformers model name.")
source = absl.flags.DEFINE_string(name="source", default=None, help="Only search chunks from this source file.")
show_chunks = absl.flags.DEFINE_boolean(
    name="show_chunks", default=True, help="Show the retrieved chunks after the answer."
)
retrieval_mode = absl.flags.DEFINE_string(
    name="retrieval_mode",
    default=None,
    help="dense, hybrid or hybrid_rerank; defaults to RETRIEVAL_MODE or the project default.",
)
score_threshold = absl.flags.DEFINE_float(
    name="score_threshold",
    default=None,
    help="Top retrieval score below which to refuse; defaults to REFUSAL_SCORE_THRESHOLD or the mode default.",
)


def _rate_from_env(name: str) -> float:
    raw = os.environ.get(name)
    if not raw:
        return 0.0
    try:
        return float(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be a number, got {raw!r}") from error


def main(argv: list[str]) -> None:
    """Answers `--question`, logging the answer, citations, retrieved chunks and query stats."""
    del argv  # Unused.
    if not question.value:
        raise absl.app.UsageError("--question is required")
    load_dotenv()
    try:
        chat_model = factory.create_chat_model()
        input_price = _rate_from_env("LLM_INPUT_COST_PER_MILLION_USD")
        output_price = _rate_from_env("LLM_OUTPUT_COST_PER_MILLION_USD")
        mode = config.resolve_retrieval_mode(retrieval_mode.value or os.environ.get("RETRIEVAL_MODE"))
        threshold = (
            score_threshold.value
            if score_threshold.value is not None
            else config.resolve_score_threshold(mode, os.environ.get("REFUSAL_SCORE_THRESHOLD"))
        )
    except ValueError as error:
        raise absl.app.UsageError(str(error)) from error
    retriever = retrieve.create_retriever(
        mode,
        embedder.Embedder(model.value),
        store.ChunkStore(pathlib.Path(chroma_dir.value)),
    )
    answerer = answer.Answerer(
        retriever,
        chat_model,
        k=k.value,
        max_context_tokens=max_context_tokens.value,
        max_output_tokens=max_output_tokens.value,
        score_threshold=threshold,
        input_price_per_million_usd=input_price,
        output_price_per_million_usd=output_price,
    )
    result = answerer.answer(question.value, source=source.value)
    absl.logging.info("Answer:\n%s", result.answer)
    if result.refused:
        top_score = f"{result.retrieved[0].confidence:.3f}" if result.retrieved else "n/a"
        absl.logging.info(
            "Refused: reason=%s top_score=%s threshold=%.3f mode=%s",
            result.refusal_reason,
            top_score,
            threshold,
            mode,
        )
    if result.citations:
        cited = ", ".join(f"{citation.source}, p. {citation.page}" for citation in result.citations)
        absl.logging.info("Citations: %s", cited)
    if result.invalid_citations:
        invalid = ", ".join(f"{citation.source}, p. {citation.page}" for citation in result.invalid_citations)
        absl.logging.warning("Invalid citations (not in retrieved context): %s", invalid)
    if not result.citations and not result.invalid_citations and result.answer.strip() != prompt.REFUSAL:
        absl.logging.warning("Answer has no citations.")
    if show_chunks.value:
        used_keys = {(chunk.source, chunk.page, chunk.index) for chunk in result.used}
        absl.logging.info("Retrieved %d chunks (%d used in prompt):", len(result.retrieved), len(result.used))
        for index, chunk in enumerate(result.retrieved, start=1):
            preview = " ".join(chunk.text.split())[:120]
            marker = "" if (chunk.source, chunk.page, chunk.index) in used_keys else " [not in prompt]"
            absl.logging.info(
                "[%d] score=%.3f  %s p%d c%d%s: %s",
                index,
                chunk.score,
                chunk.source,
                chunk.page,
                chunk.index,
                marker,
                preview,
            )
    absl.logging.info(
        "Stats: model=%s tokens=%d/%d llm_latency=%.3fs total_latency=%.3fs cost_usd=%.6f",
        result.model,
        result.input_tokens,
        result.output_tokens,
        result.llm_latency_seconds,
        result.total_latency_seconds,
        result.cost_usd,
    )


if __name__ == "__main__":
    absl.app.run(main)
