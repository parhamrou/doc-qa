"""Loads and validates the evaluation questions."""

import dataclasses
import json
import pathlib

_REQUIRED_KEYS = {"id", "question", "answer", "answerable", "source", "page"}


@dataclasses.dataclass(frozen=True)
class EvalQuestion:
    """One calibration/evaluation question: answerable with a source page, or out-of-scope."""

    id: str
    question: str
    answer: str | None
    answerable: bool
    source: str | None
    page: int | None


def _parse_question(raw: object, index: int) -> EvalQuestion:
    if not isinstance(raw, dict) or set(raw) != _REQUIRED_KEYS:
        raise ValueError(f"Question {index} must be an object with keys {sorted(_REQUIRED_KEYS)}")
    question_id = raw["id"]
    question = raw["question"]
    answerable = raw["answerable"]
    answer = raw["answer"]
    source = raw["source"]
    page = raw["page"]
    if not isinstance(question_id, str) or not question_id.strip():
        raise ValueError(f"Question {index} has an invalid id")
    if not isinstance(question, str):
        raise TypeError(f"Question {question_id} text must be a string")
    if not question.strip():
        raise ValueError(f"Question {question_id} has empty question text")
    if not isinstance(answerable, bool):
        raise TypeError(f"Question {question_id} answerable must be true or false")
    if answerable:
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"Answerable question {question_id} needs an answer")
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f"Answerable question {question_id} needs a source")
        if not isinstance(page, int) or isinstance(page, bool) or page < 1:
            raise ValueError(f"Answerable question {question_id} needs a positive integer page")
    elif answer is not None or source is not None or page is not None:
        raise ValueError(f"Unanswerable question {question_id} must have null answer, source and page")
    return EvalQuestion(
        id=question_id,
        question=question,
        answer=answer,
        answerable=answerable,
        source=source,
        page=page,
    )


def load_questions(path: pathlib.Path) -> list[EvalQuestion]:
    """Reads JSON questions, validates every entry and rejects duplicate ids."""
    raw_questions = json.loads(path.read_text())
    if not isinstance(raw_questions, list):
        raise TypeError("Questions file must contain a JSON list")
    loaded = [_parse_question(raw, index) for index, raw in enumerate(raw_questions)]
    ids = [question.id for question in loaded]
    if len(ids) != len(set(ids)):
        raise ValueError("Question ids must be unique")
    return loaded
