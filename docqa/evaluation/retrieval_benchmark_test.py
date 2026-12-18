import absl.testing.absltest

from docqa.evaluation import retrieval_benchmark, retrieval_questions
from docqa.retrieval.base import RetrievalHit


def _item(question_id: str = "q1", kind: str = "natural", source: str = "a.pdf", page: int = 1):
    return retrieval_questions.RetrievalQuestion(
        id=question_id,
        question="q",
        source=source,
        page=page,
        kind=kind,
    )


def _hit(source: str, page: int, score: float = 1.0) -> RetrievalHit:
    return RetrievalHit(source=source, page=page, index=0, text="t", score=score)


def _record(
    rank: int | None,
    kind: str = "natural",
    latency_ms: float = 10.0,
) -> dict:
    item = _item(kind=kind)
    hits = (
        [_hit("x.pdf", 99) for _ in range(rank - 1)] + [_hit("a.pdf", 1)] if rank is not None else [_hit("x.pdf", 99)]
    )
    return {
        "id": f"q{rank}",
        "kind": kind,
        **retrieval_benchmark.score_hits(hits, item),
        "latency_ms": latency_ms,
    }


class ScoreHitsTest(absl.testing.absltest.TestCase):
    def test_rank_one_top1_and_zero_result_false(self) -> None:
        metrics = retrieval_benchmark.score_hits([_hit("a.pdf", 1)], _item())

        self.assertEqual(metrics["rank"], 1)
        self.assertTrue(metrics["hit_at_5"])
        self.assertTrue(metrics["top1"])
        self.assertEqual(metrics["reciprocal_rank_at_5"], 1.0)
        self.assertEqual(metrics["reciprocal_rank_at_10"], 1.0)
        self.assertFalse(metrics["zero_result"])

    def test_rank_outside_cutoffs_and_missing_gold(self) -> None:
        hits = [_hit("x.pdf", 2) for _ in range(5)] + [_hit("a.pdf", 1)]
        metrics = retrieval_benchmark.score_hits(hits, _item())
        self.assertEqual(metrics["rank"], 6)
        self.assertFalse(metrics["hit_at_5"])
        self.assertFalse(metrics["top1"])
        self.assertEqual(metrics["reciprocal_rank_at_5"], 0.0)
        self.assertAlmostEqual(metrics["reciprocal_rank_at_10"], 1 / 6)
        self.assertTrue(metrics["zero_result"])
        missing = retrieval_benchmark.score_hits([_hit("x.pdf", 2)], _item())
        self.assertIsNone(missing["rank"])
        self.assertEqual(missing["reciprocal_rank_at_10"], 0.0)
        self.assertTrue(missing["zero_result"])


class AggregateRecordsTest(absl.testing.absltest.TestCase):
    def test_aggregate_and_kind_breakdown(self) -> None:
        records = [
            _record(1, kind="natural", latency_ms=10.0),
            _record(2, kind="natural", latency_ms=20.0),
            _record(6, kind="exact", latency_ms=30.0),
            _record(None, kind="exact", latency_ms=40.0),
        ]

        aggregate = retrieval_benchmark.aggregate_records(records)
        self.assertEqual(aggregate["queries"], 4)
        self.assertAlmostEqual(aggregate["recall_at_5"], 0.5)
        self.assertAlmostEqual(aggregate["mrr_at_5"], (1 + 0.5) / 4)
        self.assertAlmostEqual(aggregate["mrr_at_10"], (1 + 0.5 + 1 / 6) / 4)
        self.assertAlmostEqual(aggregate["top1_rate"], 0.25)
        self.assertAlmostEqual(aggregate["zero_result_rate"], 0.5)
        self.assertEqual(aggregate["p50_latency_ms"], 20.0)
        self.assertEqual(aggregate["p95_latency_ms"], 40.0)

        grouped = retrieval_benchmark.group_by_kind(records)
        self.assertEqual(list(grouped), ["natural", "exact"])
        self.assertAlmostEqual(grouped["natural"]["recall_at_5"], 1.0)
        self.assertAlmostEqual(grouped["exact"]["recall_at_5"], 0.0)

    def test_empty_records_are_zeroed(self) -> None:
        aggregate = retrieval_benchmark.aggregate_records([])
        self.assertEqual(aggregate["queries"], 0)
        self.assertEqual(aggregate["recall_at_5"], 0.0)
        self.assertEqual(aggregate["p95_latency_ms"], 0.0)


if __name__ == "__main__":
    absl.testing.absltest.main()
