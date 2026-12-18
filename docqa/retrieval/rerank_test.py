import absl.testing.absltest

from docqa.retrieval import rerank
from docqa.retrieval.base import RetrievalHit


def _hit(page: int) -> RetrievalHit:
    return RetrievalHit(source="a.pdf", page=page, index=0, text=f"text {page}", score=0.0)


class CrossEncoderRerankerTest(absl.testing.absltest.TestCase):
    def test_reorders_candidates_with_injected_scorer(self) -> None:
        calls: list[tuple[str, list[str]]] = []

        def scorer(question: str, texts: list[str]) -> list[float]:
            calls.append((question, list(texts)))
            return [0.1, 0.9, 0.4]

        reranker = rerank.CrossEncoderReranker(scorer=scorer)

        results = reranker.rerank("question", [_hit(1), _hit(2), _hit(3)], top_k=2)

        self.assertEqual([hit.page for hit in results], [2, 3])
        self.assertEqual([hit.score for hit in results], [0.9, 0.4])
        self.assertEqual(calls, [("question", ["text 1", "text 2", "text 3"])])

    def test_empty_candidates_skip_scorer_and_rejects_mismatch(self) -> None:
        calls = []

        def scorer(question: str, texts: list[str]) -> list[float]:
            calls.append((question, list(texts)))
            return [1.0]

        reranker = rerank.CrossEncoderReranker(scorer=scorer)
        self.assertEqual(reranker.rerank("question", []), [])
        self.assertEqual(calls, [])
        with self.assertRaises(ValueError):
            reranker.rerank("question", [_hit(1), _hit(2)])
        with self.assertRaises(ValueError):
            reranker.rerank("   ", [_hit(1)])
        with self.assertRaises(ValueError):
            reranker.rerank("question", [_hit(1)], top_k=0)


if __name__ == "__main__":
    absl.testing.absltest.main()
