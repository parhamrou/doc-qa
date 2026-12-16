"""Shows retrieved chunks and the exact prompt: `python -m docqa.answering.preview_prompt --question="..."`."""

import pathlib

import absl.app
import absl.flags
import absl.logging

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


def main(argv: list[str]) -> None:
    """Retrieves chunks for `--question` and logs distances plus the system and user messages."""
    del argv  # Unused.
    if not question.value:
        raise absl.app.UsageError("--question is required")
    retriever = retrieve.Retriever(
        embedder.Embedder(model.value),
        store.ChunkStore(pathlib.Path(chroma_dir.value)),
    )
    results = retriever.retrieve(question.value, k=k.value, source=source.value)
    absl.logging.info("Retrieved %d chunks", len(results))
    for result in results:
        absl.logging.info("distance=%.3f  %s p%d c%d", result.distance, result.source, result.page, result.index)
    messages = prompt.build_prompt(question.value, results, max_context_tokens=max_context_tokens.value)
    for message in messages:
        absl.logging.info("--- %s ---\n%s", message.role, message.content)


if __name__ == "__main__":
    absl.app.run(main)
