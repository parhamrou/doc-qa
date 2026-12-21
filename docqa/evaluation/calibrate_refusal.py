"""Sweeps refusal thresholds over the evaluation questions using retrieval only."""

import os
import pathlib

import absl.app
import absl.flags
import absl.logging

from docqa import config
from docqa.answering import retrieve
from docqa.evaluation import questions, refusal_metrics
from docqa.index import embedder, store

questions_path = absl.flags.DEFINE_string(
    name="questions", default="eval/questions.json", help="Path to the evaluation questions JSON."
)
chroma_dir = absl.flags.DEFINE_string(name="chroma_dir", default="data/chroma", help="Persistent index directory.")
model = absl.flags.DEFINE_string(name="model", default=embedder.MODEL_NAME, help="Sentence-transformers model name.")
k = absl.flags.DEFINE_integer(name="k", default=4, help="Chunks retrieved per question.")
retrieval_mode = absl.flags.DEFINE_string(
    name="retrieval_mode",
    default=None,
    help="dense, hybrid or hybrid_rerank; defaults to RETRIEVAL_MODE or the project default.",
)
thresholds = absl.flags.DEFINE_string(
    name="thresholds",
    default=None,
    help="Comma-separated score thresholds to sweep; defaults to the grid for the retrieval mode.",
)


def _parse_thresholds(raw: str) -> list[float]:
    parsed = [float(part.strip()) for part in raw.split(",") if part.strip()]
    if not parsed:
        raise ValueError("At least one threshold is required")
    return parsed


def main(argv: list[str]) -> None:
    """Scores every eval question for one retrieval mode, logging per-question scores and the threshold sweep."""
    del argv  # Unused.
    mode = config.resolve_retrieval_mode(retrieval_mode.value or os.environ.get("RETRIEVAL_MODE"))
    loaded_questions = questions.load_questions(pathlib.Path(questions_path.value))
    retriever = retrieve.create_retriever(
        mode,
        embedder.Embedder(model.value),
        store.ChunkStore(pathlib.Path(chroma_dir.value)),
    )
    scores = [refusal_metrics.score_question(retriever, item, k.value) for item in loaded_questions]
    answerable = [score for score in scores if score.question.answerable]
    hits = sum(1 for score in answerable if score.hit_at_k)
    absl.logging.info(
        "Mode: %s | Answerable: %d, hit@%d: %d/%d (%.0f%%) | Unanswerable: %d",
        mode,
        len(answerable),
        k.value,
        hits,
        len(answerable),
        100 * hits / len(answerable) if answerable else 0.0,
        len(scores) - len(answerable),
    )
    for score in scores:
        top1 = f"{score.top1_score:.4f}" if score.top1_score is not None else "none"
        kind = "in " if score.question.answerable else "out"
        hit = "" if score.hit_at_k is None else f"hit={score.hit_at_k}"
        absl.logging.info(
            "%s %s top1=%s %s p%s %s", score.question.id, kind, top1, score.top1_source, score.top1_page, hit
        )
    grid = _parse_thresholds(thresholds.value) if thresholds.value else list(config.DEFAULT_THRESHOLD_GRIDS[mode])
    metrics_list = refusal_metrics.sweep(scores, grid)
    absl.logging.info("threshold  false_refusals  out_of_scope_refused  balanced_accuracy")
    for item in metrics_list:
        absl.logging.info(
            "%.4f     %2d/%-2d          %2d/%-2d                 %.3f",
            item.threshold,
            item.false_refusals,
            item.answerable_total,
            item.unanswerable_refused,
            item.unanswerable_total,
            item.balanced_accuracy,
        )
    best = refusal_metrics.choose_threshold(metrics_list)
    absl.logging.info(
        "Suggested threshold for %s: %.4f (false refusals %d/%d, out-of-scope refused %d/%d, balanced accuracy %.3f)",
        mode,
        best.threshold,
        best.false_refusals,
        best.answerable_total,
        best.unanswerable_refused,
        best.unanswerable_total,
        best.balanced_accuracy,
    )


if __name__ == "__main__":
    absl.app.run(main)
