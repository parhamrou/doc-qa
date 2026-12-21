"""Helpers for the Streamlit app: state serialization, formatting, uploads and secrets."""

import collections.abc
import os
import pathlib
import typing

from docqa.answering import answer
from docqa.index import builder, embedder

_SECRET_KEYS = (
    "LLM_PROVIDER",
    "LLM_MODEL",
    "LLM_API_KEY",
    "LLM_BASE_URL",
    "GEMINI_API_KEY",
    "GROQ_API_KEY",
    "OPENROUTER_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "RETRIEVAL_MODE",
    "REFUSAL_SCORE_THRESHOLD",
    "LLM_INPUT_COST_PER_MILLION_USD",
    "LLM_OUTPUT_COST_PER_MILLION_USD",
)


def _citation_dicts(citations: collections.abc.Sequence[answer.Citation]) -> list[dict]:
    return [{"source": citation.source, "page": citation.page} for citation in citations]


def result_to_state(question: str, result: answer.AnswerResult) -> dict:
    """Converts an AnswerResult into a JSON/session-friendly dict for chat history."""
    used_keys = {(chunk.source, chunk.page, chunk.index) for chunk in result.used}
    retrieved = [
        {
            "source": chunk.source,
            "page": chunk.page,
            "index": chunk.index,
            "score": chunk.score,
            "gate_score": chunk.gate_score,
            "text": chunk.text,
            "used": (chunk.source, chunk.page, chunk.index) in used_keys,
        }
        for chunk in result.retrieved
    ]
    return {
        "question": question,
        "answer": result.answer,
        "citations": _citation_dicts(result.citations),
        "invalid_citations": _citation_dicts(result.invalid_citations),
        "refused": result.refused,
        "refusal_reason": result.refusal_reason,
        "retrieved": retrieved,
        "stats": {
            "model": result.model,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "llm_latency_seconds": result.llm_latency_seconds,
            "total_latency_seconds": result.total_latency_seconds,
            "cost_usd": result.cost_usd,
        },
    }


def format_citations(citations: collections.abc.Sequence[dict]) -> str:
    """Formats citation dicts like `NIST.AI.100-1.pdf, p. 17` for display."""
    return ", ".join(f"{item['source']}, p. {item['page']}" for item in citations)


def format_stats(stats: dict) -> str:
    """Formats model, token, latency and cost stats as one markdown line."""
    return (
        f"**Model:** `{stats['model']}` · **Tokens:** {stats['input_tokens']} in / {stats['output_tokens']} out · "
        f"**LLM latency:** {stats['llm_latency_seconds']:.2f}s · "
        f"**Total latency:** {stats['total_latency_seconds']:.2f}s · "
        f"**Cost:** ${stats['cost_usd']:.6f}"
    )


def load_secrets_into_env(
    secrets: typing.Any,
    env: typing.MutableMapping[str, str] | None = None,
) -> None:
    """Copies known secret keys into the environment without overriding existing values."""
    target = os.environ if env is None else env
    for key in _SECRET_KEYS:
        if target.get(key):
            continue
        try:
            value = secrets[key]
        except (KeyError, TypeError):
            continue
        if value:
            target[key] = str(value)


def save_uploaded_pdfs(files: collections.abc.Sequence[typing.Any], directory: pathlib.Path) -> list[pathlib.Path]:
    """Writes uploaded PDFs to `directory`, rejecting non-PDF names and empty uploads."""
    if not files:
        raise ValueError("Upload at least one PDF")
    directory.mkdir(parents=True, exist_ok=True)
    saved: list[pathlib.Path] = []
    for uploaded in files:
        name = pathlib.Path(str(uploaded.name)).name
        if not name.lower().endswith(".pdf"):
            raise ValueError(f"Not a PDF file: {name}")
        path = directory / name
        path.write_bytes(uploaded.getvalue())
        saved.append(path)
    return saved


def build_upload_index(
    files: collections.abc.Sequence[typing.Any],
    work_dir: pathlib.Path,
    text_embedder: embedder.SupportsEmbedding,
    chunk_size_tokens: int,
    overlap_tokens: int,
) -> pathlib.Path:
    """Saves uploaded PDFs and builds a fresh persistent Chroma index for this session."""
    pdf_dir = work_dir / "pdfs"
    index_dir = work_dir / "index"
    save_uploaded_pdfs(files, pdf_dir)
    builder.build_index(
        pdf_dir,
        index_dir,
        text_embedder,
        chunk_size_tokens=chunk_size_tokens,
        overlap_tokens=overlap_tokens,
    )
    return index_dir
