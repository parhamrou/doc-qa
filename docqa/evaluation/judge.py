"""LLM-as-judge scoring for faithfulness, answer relevance and correctness."""

import dataclasses
import json
import re

from docqa.answering import answer, prompt
from docqa.evaluation import questions
from docqa.llm import base

_SYSTEM_PROMPT = (
    "You are a strict evaluator of a document question-answering system.\n"
    "You will receive a question, an expected answer, the system's answer, and the retrieved context.\n"
    "Score each dimension from 1 (poor) to 5 (excellent):\n"
    "- faithfulness: every factual claim in the system answer is supported by the retrieved context; "
    "unsupported or contradicted claims lower the score.\n"
    "- answer_relevance: how directly and completely the system answer addresses the question.\n"
    "- correctness: how well the system answer agrees with the expected answer.\n"
    'Return ONLY a JSON object with keys "faithfulness", "answer_relevance", "correctness" (numbers 1-5) '
    'and "reason" (one short sentence). No markdown fences or extra text.'
)
_JSON_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclasses.dataclass(frozen=True)
class JudgeScore:
    """Judge scores for one answer."""

    faithfulness: float
    answer_relevance: float
    correctness: float
    reason: str


def _extract_json_object(text: str) -> str:
    fenced = _JSON_FENCE.search(text)
    candidate = fenced.group(1).strip() if fenced else text.strip()
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("Judge response did not contain a JSON object")
    return candidate[start : end + 1]


def parse_judge_response(text: str) -> JudgeScore:
    """Parses and validates the judge's strict JSON response."""
    data = json.loads(_extract_json_object(text))
    if not isinstance(data, dict):
        raise TypeError("Judge response must be a JSON object")
    scores: dict[str, float] = {}
    for key in ("faithfulness", "answer_relevance", "correctness"):
        value = data.get(key)
        if isinstance(value, bool) or not isinstance(value, int | float) or not 1 <= value <= 5:
            raise ValueError(f"Judge score {key!r} must be a number between 1 and 5, got {value!r}")
        scores[key] = float(value)
    reason = data.get("reason", "")
    if not isinstance(reason, str):
        reason = str(reason)
    return JudgeScore(**scores, reason=reason)


def build_judge_messages(item: questions.EvalQuestion, result: answer.AnswerResult) -> list[base.ChatMessage]:
    """Builds the judge conversation from the question, expected answer, system answer and used context."""
    user_prompt = (
        f"Question: {item.question}\n\n"
        f"Expected answer: {item.answer or ''}\n\n"
        f"System answer: {result.answer}\n\n"
        f"Retrieved context:\n{prompt.format_context(result.used)}"
    )
    return [
        base.ChatMessage(role="system", content=_SYSTEM_PROMPT),
        base.ChatMessage(role="user", content=user_prompt),
    ]


class Judge:
    """Scores grounded answers with the configured chat model at temperature 0."""

    def __init__(self, chat_model: base.ChatModel) -> None:
        self._chat_model = chat_model

    def score(self, item: questions.EvalQuestion, result: answer.AnswerResult) -> JudgeScore:
        """Requests one JSON judgement for an answerable question."""
        completion = self._chat_model.complete(
            build_judge_messages(item, result),
            max_output_tokens=200,
            temperature=0.0,
        )
        return parse_judge_response(completion.text)
