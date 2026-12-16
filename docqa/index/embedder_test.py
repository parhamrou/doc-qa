import math

import absl.testing.absltest

from docqa.index import embedder


class EmbedderTest(absl.testing.absltest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.embedder = embedder.Embedder()

    def test_reports_model_limits_and_token_counts(self) -> None:
        self.assertEqual(self.embedder.max_tokens, 512)
        self.assertEqual(self.embedder.dimension, 384)
        self.assertGreater(self.embedder.count_tokens("What is the AI RMF?"), 0)
        self.assertEqual(self.embedder.count_tokens(""), 0)

    def test_embeddings_are_unit_length(self) -> None:
        vectors = self.embedder.embed_texts(["alpha", "beta"])

        self.assertLen(vectors, 2)
        self.assertLen(vectors[0], 384)
        for vector in vectors:
            self.assertAlmostEqual(math.sqrt(sum(value * value for value in vector)), 1.0, places=4)

    def test_similar_meaning_is_closer_than_unrelated_text(self) -> None:
        vectors = self.embedder.embed_texts(
            [
                "risk assessment before deployment",
                "evaluate risks before launch",
                "best pizza in Gottingen",
            ]
        )

        related = sum(a * b for a, b in zip(vectors[0], vectors[1], strict=True))
        unrelated = sum(a * b for a, b in zip(vectors[0], vectors[2], strict=True))

        self.assertGreater(related, unrelated)

    def test_query_instruction_ranks_the_relevant_passage_first(self) -> None:
        passages = self.embedder.embed_texts(
            [
                "The AI RMF suggests measuring risks before deployment.",
                "Margherita pizza uses tomato, mozzarella and basil.",
            ]
        )
        query = self.embedder.embed_query("How should risks be handled before deployment?")

        scores = [sum(q * p for q, p in zip(query, passage, strict=True)) for passage in passages]

        self.assertGreater(scores[0], scores[1])

    def test_empty_texts_returns_empty_list(self) -> None:
        self.assertEqual(self.embedder.embed_texts([]), [])


if __name__ == "__main__":
    absl.testing.absltest.main()
