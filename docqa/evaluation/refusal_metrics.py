"""Retrieval scoring and refusal-threshold metrics (library; no CLI flags)."""

import dataclasses

from docqa.answering import retrieve
from docqa.evaluation import questions
from docqa.index import store

DEFAULT_THRESHOLDS = (0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60)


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
