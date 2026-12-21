"""Retrieval scoring and refusal-threshold metrics (library; no CLI flags)."""

import dataclasses

from docqa.evaluation import questions
from docqa.retrieval import base as retrieval_base
from docqa.retrieval.base import RetrievalHit


@dataclasses.dataclass(frozen=True)
class QuestionScore:
    """Retrieval result for one evaluation question."""

    question: questions.EvalQuestion
    top1_score: float | None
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


def _hit_at_k(results: list[RetrievalHit], question: questions.EvalQuestion) -> bool:
    return any(result.source == question.source and result.page == question.page for result in results)


def score_question(
    retriever: retrieval_base.Retriever,
    question: questions.EvalQuestion,
    k_chunks: int,
) -> QuestionScore:
    """Retrieves chunks for one question and records the top gate confidence and gold-page hit."""
    results = retriever.retrieve(question.question, k=k_chunks)
    top = results[0] if results else None
    return QuestionScore(
        question=question,
        top1_score=top.confidence if top is not None else None,
        top1_source=top.source if top is not None else None,
        top1_page=top.page if top is not None else None,
        hit_at_k=_hit_at_k(results, question) if question.answerable else None,
    )


def _is_refused(score: float | None, threshold: float) -> bool:
    return score is None or score < threshold


def threshold_metrics(scores: list[QuestionScore], threshold: float) -> ThresholdMetrics:
    """Computes false refusals on answerable questions and refusals on out-of-scope questions."""
    answerable = [score for score in scores if score.question.answerable]
    unanswerable = [score for score in scores if not score.question.answerable]
    false_refusals = sum(1 for score in answerable if _is_refused(score.top1_score, threshold))
    unanswerable_refused = sum(1 for score in unanswerable if _is_refused(score.top1_score, threshold))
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
            round(item.balanced_accuracy, 12),
            -item.false_refusals,
            item.unanswerable_refused,
            -item.threshold,
        ),
    )
