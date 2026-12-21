"""Shows retrieved chunks and the exact prompt: `python -m docqa.answering.preview_prompt --question="..."`."""

import os
import pathlib

import absl.app
import absl.flags
import absl.logging

from docqa import config
from docqa.answering import prompt, retrieve
from docqa.index import embedder, store

question = absl.flags.DEFINE_string(name="question", default=None, help="Question to retrieve for.")
k = absl.flags.DEFINE_integer(name="k", default=4, help="Chunks to retrieve.")
max_context_tokens = absl.flags.DEFINE_integer(
    name="max_context_tokens", default=2000, help="Token budget for the context block."
)
chroma_dir = absl.flags.DEFINE_string(name="chroma_dir", default="data/chroma", help="Persistent index directory.")
model = absl.flags.DEFINE_string(name="model", default=embedder.MODEL_NAME, help="Sentence-transformers model name.")
source = absl.flags.DEFINE_string(name="source", default=None, help="Only search chunks from this source file.")
retrieval_mode = absl.flags.DEFINE_string(
    name="retrieval_mode",
    default=None,
    help="dense, hybrid or hybrid_rerank; defaults to RETRIEVAL_MODE or the project default.",
)


def main(argv: list[str]) -> None:
    """Retrieves chunks for `--question` and logs scores plus the system and user messages."""
    del argv  # Unused.
    if not question.value:
        raise absl.app.UsageError("--question is required")
    mode = config.resolve_retrieval_mode(retrieval_mode.value or os.environ.get("RETRIEVAL_MODE"))
    retriever = retrieve.create_retriever(
        mode,
        embedder.Embedder(model.value),
        store.ChunkStore(pathlib.Path(chroma_dir.value)),
    )
    results = retriever.retrieve(question.value, k=k.value, source=source.value)
    absl.logging.info("Retrieved %d chunks (mode %s)", len(results), mode)
    for result in results:
        absl.logging.info("score=%.3f  %s p%d c%d", result.score, result.source, result.page, result.index)
    messages = prompt.build_prompt(question.value, results, max_context_tokens=max_context_tokens.value)
    for message in messages:
        absl.logging.info("--- %s ---\n%s", message.role, message.content)


if __name__ == "__main__":
    absl.app.run(main)
