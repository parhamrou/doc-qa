"""Sweeps refusal thresholds over the evaluation questions using retrieval only."""

import dataclasses
import pathlib

import absl.app
import absl.flags
import absl.logging

from docqa.answering import retrieve
from docqa.evaluation import questions
from docqa.index import embedder, store

DEFAULT_THRESHOLDS = (0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60)

questions_path = absl.flags.DEFINE_string(
    name="questions", default="eval/questions.json", help="Path to the evaluation questions JSON."
)
chroma_dir = absl.flags.DEFINE_string(name="chroma_dir", default="data/chroma", help="Persistent index directory.")
model = absl.flags.DEFINE_string(name="model", default=embedder.MODEL_NAME, help="Sentence-transformers model name.")
k = absl.flags.DEFINE_integer(name="k", default=4, help="Chunks retrieved per question.")
thresholds = absl.flags.DEFINE_string(
    name="thresholds",
    default=",".join(f"{threshold:.2f}" for threshold in DEFAULT_THRESHOLDS),
    help="Comma-separated cosine-distance thresholds to sweep.",
)


@dataclasses.dataclass(frozen=True)
class QuestionScore:
    """Retrieval result for one evaluation question."""

    question: questions.EvalQuestion
    top1_distance: float | None
    top1_source: str | None
    top1_page: int | None
    hit_at_k: bool | None


@dataclasses.dataclass(frozen=True)
class ThresholdMetrics:
    """Confusion counts and balanced accuracy for one refusal threshold."""

    threshold: float
    answerable_total: int
    false_refusals: int
    unanswerable_total: int
    unanswerable_refused: int
    balanced_accuracy: float


def _hit_at_k(results: list[store.SearchResult], question: questions.EvalQuestion) -> bool:
    return any(result.source == question.source and result.page == question.page for result in results)


def score_question(retriever: retrieve.Retriever, question: questions.EvalQuestion, k_chunks: int) -> QuestionScore:
    """Retrieves chunks for one question and records the top distance and gold-page hit."""
    results = retriever.retrieve(question.question, k=k_chunks)
    top = results[0] if results else None
    return QuestionScore(
        question=question,
        top1_distance=top.distance if top is not None else None,
        top1_source=top.source if top is not None else None,
        top1_page=top.page if top is not None else None,
        hit_at_k=_hit_at_k(results, question) if question.answerable else None,
    )


def _is_refused(distance: float | None, threshold: float) -> bool:
    return distance is None or distance > threshold


def threshold_metrics(scores: list[QuestionScore], threshold: float) -> ThresholdMetrics:
    """Computes false refusals on answerable questions and refusals on out-of-scope questions."""
    answerable = [score for score in scores if score.question.answerable]
    unanswerable = [score for score in scores if not score.question.answerable]
    false_refusals = sum(1 for score in answerable if _is_refused(score.top1_distance, threshold))
    unanswerable_refused = sum(1 for score in unanswerable if _is_refused(score.top1_distance, threshold))
    specificity = 1 - false_refusals / len(answerable) if answerable else 0.0
    sensitivity = unanswerable_refused / len(unanswerable) if unanswerable else 0.0
    return ThresholdMetrics(
        threshold=threshold,
        answerable_total=len(answerable),
        false_refusals=false_refusals,
        unanswerable_total=len(unanswerable),
        unanswerable_refused=unanswerable_refused,
        balanced_accuracy=(specificity + sensitivity) / 2,
    )


def sweep(scores: list[QuestionScore], candidate_thresholds: list[float]) -> list[ThresholdMetrics]:
    """Computes metrics for every candidate threshold in order."""
    return [threshold_metrics(scores, threshold) for threshold in candidate_thresholds]


def choose_threshold(metrics_list: list[ThresholdMetrics]) -> ThresholdMetrics:
    """Picks the best balanced accuracy, preferring fewer false refusals, more out-of-scope refusals, smaller threshold."""
    if not metrics_list:
        raise ValueError("At least one threshold is required")
    return max(
        metrics_list,
        key=lambda item: (
            item.balanced_accuracy,
            -item.false_refusals,
            item.unanswerable_refused,
            -item.threshold,
        ),
    )


def _parse_thresholds(raw: str) -> list[float]:
    parsed = [float(part.strip()) for part in raw.split(",") if part.strip()]
    if not parsed:
        raise ValueError("At least one threshold is required")
    return parsed


def main(argv: list[str]) -> None:
    """Scores every eval question, logs per-question distances/hits and the threshold trade-off table."""
    del argv  # Unused.
    loaded_questions = questions.load_questions(pathlib.Path(questions_path.value))
    retriever = retrieve.Retriever(
        embedder.Embedder(model.value),
        store.ChunkStore(pathlib.Path(chroma_dir.value)),
    )
    scores = [score_question(retriever, item, k.value) for item in loaded_questions]
    answerable = [score for score in scores if score.question.answerable]
    hits = sum(1 for score in answerable if score.hit_at_k)
    absl.logging.info(
        "Answerable: %d, hit@%d: %d/%d (%.0f%%) | Unanswerable: %d",
        len(answerable),
        k.value,
        hits,
        len(answerable),
        100 * hits / len(answerable) if answerable else 0.0,
        len(scores) - len(answerable),
    )
    for score in scores:
        distance = f"{score.top1_distance:.3f}" if score.top1_distance is not None else "none"
        kind = "in " if score.question.answerable else "out"
        hit = "" if score.hit_at_k is None else f"hit={score.hit_at_k}"
        absl.logging.info(
            "%s %s top1=%s %s p%s %s", score.question.id, kind, distance, score.top1_source, score.top1_page, hit
        )
    metrics_list = sweep(scores, _parse_thresholds(thresholds.value))
    absl.logging.info("threshold  false_refusals  out_of_scope_refused  balanced_accuracy")
    for item in metrics_list:
        absl.logging.info(
            "%.2f       %2d/%-2d          %2d/%-2d                 %.3f",
            item.threshold,
            item.false_refusals,
            item.answerable_total,
            item.unanswerable_refused,
            item.unanswerable_total,
            item.balanced_accuracy,
        )
    best = choose_threshold(metrics_list)
    absl.logging.info(
        "Suggested threshold: %.2f (false refusals %d/%d, out-of-scope refused %d/%d, balanced accuracy %.3f)",
        best.threshold,
        best.false_refusals,
        best.answerable_total,
        best.unanswerable_refused,
        best.unanswerable_total,
        best.balanced_accuracy,
    )


if __name__ == "__main__":
    absl.app.run(main)
