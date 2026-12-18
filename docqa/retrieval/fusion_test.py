import absl.testing.absltest

from docqa.retrieval import fusion
from docqa.retrieval.base import RetrievalHit


def _hit(page: int, score: float, source: str = "a.pdf") -> RetrievalHit:
    return RetrievalHit(source=source, page=page, index=0, text=f"page {page}", score=score)


class ReciprocalRankFusionTest(absl.testing.absltest.TestCase):
    def test_sums_reciprocal_ranks_across_lists(self) -> None:
        first = [_hit(1, 0.9), _hit(2, 0.8)]
        second = [_hit(3, 12.0), _hit(2, 7.0)]

        fused = fusion.reciprocal_rank_fusion([first, second], k=60)

        self.assertEqual([hit.page for hit in fused], [2, 1, 3])
        self.assertAlmostEqual(fused[0].score, 1 / 62 + 1 / 62)
        self.assertAlmostEqual(fused[1].score, 1 / 61)
        self.assertAlmostEqual(fused[2].score, 1 / 61)
        self.assertEqual(fused[0].text, "page 2")

    def test_duplicate_key_in_one_list_counts_once(self) -> None:
        first = [_hit(1, 0.9), _hit(1, 0.8), _hit(2, 0.7)]

        fused = fusion.reciprocal_rank_fusion([first], k=60)

        self.assertEqual([hit.page for hit in fused], [1, 2])
        self.assertAlmostEqual(fused[0].score, 1 / 61)
        self.assertAlmostEqual(fused[1].score, 1 / 62)

    def test_accepts_empty_input_and_rejects_invalid_k(self) -> None:
        self.assertEqual(fusion.reciprocal_rank_fusion([]), [])
        self.assertEqual(fusion.reciprocal_rank_fusion([[], []]), [])
        with self.assertRaises(ValueError):
            fusion.reciprocal_rank_fusion([[_hit(1, 1.0)]], k=0)


if __name__ == "__main__":
    absl.testing.absltest.main()
