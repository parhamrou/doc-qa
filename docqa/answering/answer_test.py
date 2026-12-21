import absl.testing.absltest

from docqa.answering import answer, prompt
from docqa.llm import base
from docqa.retrieval.base import RetrievalHit


def _word_count(text: str) -> int:
    return len(text.split())


class _FakeRetriever:
    def __init__(self, results: list[RetrievalHit]) -> None:
        self.results = results
        self.calls: list[tuple[str, int, str | None]] = []

    def retrieve(self, question: str, k: int = 4, source: str | None = None) -> list[RetrievalHit]:
        self.calls.append((question, k, source))
        return self.results[:k]


class _FakeChatModel:
    provider = "fake"
    model = "fake-model"

    def __init__(self, text: str, input_tokens: int = 10, output_tokens: int = 5, latency: float = 0.25) -> None:
        self.text = text
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.latency = latency
        self.calls: list[tuple[list[base.ChatMessage], int | None]] = []

    def complete(
        self,
        messages: list[base.ChatMessage],
        max_output_tokens: int | None = None,
        temperature: float | None = None,
    ) -> base.Completion:
        self.calls.append((list(messages), max_output_tokens))
        return base.Completion(
            text=self.text,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            model=self.model,
            latency_seconds=self.latency,
        )


class AnswererTest(absl.testing.absltest.TestCase):
    def setUp(self) -> None:
        self.results = [
            RetrievalHit(source="a.pdf", page=3, index=0, text="Risks are measured before launch.", score=0.9),
            RetrievalHit(source="b.pdf", page=7, index=1, text="Governance actions are listed.", score=0.8),
        ]

    def test_returns_answer_valid_citations_and_stats(self) -> None:
        model = _FakeChatModel(
            "Risks are measured [a.pdf, p. 3] and governance is listed [b.pdf, p. 7]. Repeated [a.pdf, p. 3]."
        )
        answerer = answer.Answerer(
            _FakeRetriever(self.results),
            model,
            k=2,
            max_output_tokens=123,
            token_count=_word_count,
        )

        result = answerer.answer("How are risks handled?", source="a.pdf")

        self.assertEqual(result.answer, model.text)
        self.assertEqual(
            result.citations,
            [answer.Citation(source="a.pdf", page=3), answer.Citation(source="b.pdf", page=7)],
        )
        self.assertEqual(result.invalid_citations, [])
        self.assertEqual(result.retrieved, self.results)
        self.assertEqual(result.used, self.results)
        self.assertEqual((result.model, result.input_tokens, result.output_tokens), ("fake-model", 10, 5))
        self.assertEqual(result.llm_latency_seconds, 0.25)
        self.assertGreaterEqual(result.total_latency_seconds, 0.0)
        self.assertEqual(result.cost_usd, 0.0)
        self.assertFalse(result.refused)
        self.assertIsNone(result.refusal_reason)
        self.assertEqual(model.calls[0][1], 123)
        self.assertEqual(len(model.calls[0][0]), 2)
        self.assertEqual(model.calls[0][0][0].role, "system")

    def test_reports_invalid_citations(self) -> None:
        model = _FakeChatModel("Risks [a.pdf, p. 3] and a made-up page [wrong.pdf, p. 9].")
        answerer = answer.Answerer(_FakeRetriever(self.results), model, k=2, token_count=_word_count)

        result = answerer.answer("How are risks handled?")

        self.assertEqual(result.citations, [answer.Citation(source="a.pdf", page=3)])
        self.assertEqual(result.invalid_citations, [answer.Citation(source="wrong.pdf", page=9)])

    def test_empty_retrieval_refuses_without_calling_model(self) -> None:
        model = _FakeChatModel("should not be called")
        answerer = answer.Answerer(_FakeRetriever([]), model, k=2, token_count=_word_count)

        result = answerer.answer("Unrelated question?")

        self.assertEqual(result.answer, prompt.REFUSAL)
        self.assertEqual((result.citations, result.invalid_citations), ([], []))
        self.assertEqual((result.retrieved, result.used), ([], []))
        self.assertEqual((result.input_tokens, result.output_tokens, result.cost_usd), (0, 0, 0.0))
        self.assertTrue(result.refused)
        self.assertEqual(result.refusal_reason, "no_context")
        self.assertEqual(model.calls, [])

    def test_refuses_when_top_score_is_below_threshold(self) -> None:
        model = _FakeChatModel("should not be called")
        answerer = answer.Answerer(
            _FakeRetriever(self.results),
            model,
            score_threshold=0.95,
            token_count=_word_count,
        )

        result = answerer.answer("How are risks handled?")

        self.assertEqual(result.answer, prompt.REFUSAL)
        self.assertTrue(result.refused)
        self.assertEqual(result.refusal_reason, "score_threshold")
        self.assertEqual(result.retrieved, self.results)
        self.assertEqual(result.used, [])
        self.assertEqual((result.input_tokens, result.output_tokens, result.cost_usd), (0, 0, 0.0))
        self.assertEqual(model.calls, [])

    def test_top_score_equal_to_threshold_is_accepted(self) -> None:
        model = _FakeChatModel("Risks are measured [a.pdf, p. 3].")
        answerer = answer.Answerer(
            _FakeRetriever(self.results),
            model,
            score_threshold=0.9,
            token_count=_word_count,
        )

        result = answerer.answer("How are risks handled?")

        self.assertFalse(result.refused)
        self.assertEqual(result.citations, [answer.Citation(source="a.pdf", page=3)])
        self.assertLen(model.calls, 1)

    def test_non_finite_threshold_raises(self) -> None:
        with self.assertRaises(ValueError):
            answer.Answerer(_FakeRetriever(self.results), _FakeChatModel("x"), score_threshold=float("nan"))
        with self.assertRaises(ValueError):
            answer.Answerer(_FakeRetriever(self.results), _FakeChatModel("x"), score_threshold=float("inf"))

    def test_chunks_excluded_by_budget_cannot_be_cited(self) -> None:
        model = _FakeChatModel("Risks [a.pdf, p. 3] and governance [b.pdf, p. 7].")
        answerer = answer.Answerer(
            _FakeRetriever(self.results),
            model,
            k=2,
            max_context_tokens=12,
            token_count=_word_count,
        )

        result = answerer.answer("How are risks handled?")

        self.assertEqual(result.used, self.results[:1])
        self.assertEqual(result.retrieved, self.results)
        self.assertEqual(result.citations, [answer.Citation(source="a.pdf", page=3)])
        self.assertEqual(result.invalid_citations, [answer.Citation(source="b.pdf", page=7)])

    def test_cost_uses_configured_token_rates(self) -> None:
        model = _FakeChatModel("Risks [a.pdf, p. 3].", input_tokens=1000, output_tokens=500)
        answerer = answer.Answerer(
            _FakeRetriever(self.results),
            model,
            input_price_per_million_usd=1.0,
            output_price_per_million_usd=2.0,
            token_count=_word_count,
        )

        result = answerer.answer("How are risks handled?")

        self.assertAlmostEqual(result.cost_usd, 0.002)

    def test_parse_citations_handles_spacing_duplicates_and_page_variant(self) -> None:
        citations = answer.parse_citations("A [a.pdf, p. 3], B [ b.pdf , p. 12 ], C [a.pdf, p. 3], D [c.pdf, page 7].")

        self.assertEqual(
            citations,
            [
                answer.Citation(source="a.pdf", page=3),
                answer.Citation(source="b.pdf", page=12),
                answer.Citation(source="c.pdf", page=7),
            ],
        )

    def test_parse_citations_handles_multiple_citations_in_one_bracket(self) -> None:
        citations = answer.parse_citations(
            "One [a.pdf, p. 3, p. 5], two [a.pdf, p. 3; b.pdf, p. 12], three [c.pdf, p. 7, d.pdf, p. 8]."
        )

        self.assertEqual(
            citations,
            [
                answer.Citation(source="a.pdf", page=3),
                answer.Citation(source="a.pdf", page=5),
                answer.Citation(source="b.pdf", page=12),
                answer.Citation(source="c.pdf", page=7),
                answer.Citation(source="d.pdf", page=8),
            ],
        )

    def test_estimate_cost_usd(self) -> None:
        self.assertAlmostEqual(answer.estimate_cost_usd(1_000_000, 500_000, 1.0, 2.0), 2.0)
        self.assertEqual(answer.estimate_cost_usd(100, 100, 0.0, 0.0), 0.0)


if __name__ == "__main__":
    absl.testing.absltest.main()
