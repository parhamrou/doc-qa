"""Loads and validates the retrieval benchmark queries."""

import dataclasses
import json
import pathlib

_REQUIRED_KEYS = {"id", "question", "source", "page", "kind"}
KINDS = ("natural", "exact")


@dataclasses.dataclass(frozen=True)
class RetrievalQuestion:
    """One retrieval query with its gold (source, page) label and query kind."""

    id: str
    question: str
    source: str
    page: int
    kind: str


def _parse_question(raw: object, index: int) -> RetrievalQuestion:
    if not isinstance(raw, dict) or set(raw) != _REQUIRED_KEYS:
        raise ValueError(f"Retrieval question {index} must be an object with keys {sorted(_REQUIRED_KEYS)}")
    question_id = raw["id"]
    question = raw["question"]
    source = raw["source"]
    page = raw["page"]
    kind = raw["kind"]
    if not isinstance(question_id, str) or not question_id.strip():
        raise ValueError(f"Retrieval question {index} has an invalid id")
    if not isinstance(question, str):
        raise TypeError(f"Retrieval question {question_id} text must be a string")
    if not question.strip():
        raise ValueError(f"Retrieval question {question_id} has empty question text")
    if not isinstance(source, str) or not source.strip():
        raise ValueError(f"Retrieval question {question_id} needs a source")
    if not isinstance(page, int) or isinstance(page, bool) or page < 1:
        raise ValueError(f"Retrieval question {question_id} needs a positive integer page")
    if kind not in KINDS:
        raise ValueError(f"Retrieval question {question_id} has invalid kind {kind!r}; expected one of {KINDS}")
    return RetrievalQuestion(id=question_id, question=question, source=source, page=page, kind=kind)


def load_retrieval_questions(path: pathlib.Path) -> list[RetrievalQuestion]:
    """Reads JSON retrieval queries, validates every entry and rejects duplicate ids."""
    raw_questions = json.loads(path.read_text())
    if not isinstance(raw_questions, list):
        raise TypeError("Retrieval questions file must contain a JSON list")
    loaded = [_parse_question(raw, index) for index, raw in enumerate(raw_questions)]
    ids = [question.id for question in loaded]
    if len(ids) != len(set(ids)):
        raise ValueError("Retrieval question ids must be unique")
    return loaded
