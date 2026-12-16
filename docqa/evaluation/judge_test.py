import absl.testing.absltest

from docqa.answering import answer
from docqa.evaluation import judge, questions
from docqa.index.store import SearchResult
from docqa.llm import base


class _FakeJudgeModel:
    provider = "fake"
    model = "judge-model"

    def __init__(self, text: str) -> None:
        self.text = text
        self.calls: list[tuple[list[base.ChatMessage], int | None, float | None]] = []

    def complete(
        self,
        messages: list[base.ChatMessage],
        max_output_tokens: int | None = None,
        temperature: float | None = None,
    ) -> base.Completion:
        self.calls.append((list(messages), max_output_tokens, temperature))
        return base.Completion(
            text=self.text,
            input_tokens=10,
            output_tokens=10,
            model=self.model,
            latency_seconds=0.1,
        )


def _question() -> questions.EvalQuestion:
    return questions.EvalQuestion(
        id="q1",
        question="What is trustworthy AI?",
        answer="Valid and reliable, safe, fair.",
        answerable=True,
        source="a.pdf",
        page=17,
    )


def _result() -> answer.AnswerResult:
    return answer.AnswerResult(
        answer="Trustworthy AI is valid and reliable [a.pdf, p. 17].",
        citations=[answer.Citation(source="a.pdf", page=17)],
        invalid_citations=[],
        retrieved=[SearchResult(source="a.pdf", page=17, index=0, text="Valid and reliable.", distance=0.1)],
        used=[SearchResult(source="a.pdf", page=17, index=0, text="Valid and reliable.", distance=0.1)],
        model="test-model",
        input_tokens=10,
        output_tokens=10,
        llm_latency_seconds=0.1,
        total_latency_seconds=0.2,
        cost_usd=0.0,
        refused=False,
        refusal_reason=None,
    )


class ParseJudgeResponseTest(absl.testing.absltest.TestCase):
    def test_parses_fenced_json(self) -> None:
        score = judge.parse_judge_response(
            '```json\n{"faithfulness": 5, "answer_relevance": 4, "correctness": 4.5, "reason": "Good."}\n```'
        )

        self.assertEqual(
            (score.faithfulness, score.answer_relevance, score.correctness, score.reason),
            (5.0, 4.0, 4.5, "Good."),
        )

    def test_rejects_missing_or_out_of_range_scores(self) -> None:
        with self.assertRaises(ValueError):
            judge.parse_judge_response('{"faithfulness": 6, "answer_relevance": 4, "correctness": 4}')
        with self.assertRaises(ValueError):
            judge.parse_judge_response("not json")

    def test_judge_calls_model_with_temperature_zero_and_context(self) -> None:
        model = _FakeJudgeModel('{"faithfulness": 5, "answer_relevance": 5, "correctness": 4, "reason": "ok"}')

        score = judge.Judge(model).score(_question(), _result())

        self.assertEqual(score.faithfulness, 5.0)
        self.assertEqual(model.calls[0][1], 200)
        self.assertEqual(model.calls[0][2], 0.0)
        self.assertIn("Valid and reliable.", model.calls[0][0][1].content)
        self.assertIn("Expected answer: Valid and reliable, safe, fair.", model.calls[0][0][1].content)


if __name__ == "__main__":
    absl.testing.absltest.main()
