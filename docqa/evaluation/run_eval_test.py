import absl.testing.absltest

from docqa.evaluation import run_eval


def _record(
    answerable: bool,
    *,
    refused: bool = False,
    hit: bool | None = None,
    top1_correct: bool = False,
    faithfulness: float | None = None,
    answer_relevance: float | None = None,
    correctness: float | None = None,
    latency: float = 1.0,
    llm_latency: float = 0.5,
    tokens_in: int = 100,
    tokens_out: int = 20,
    valid_citations: int = 1,
    invalid_citations: int = 0,
    cost: float = 0.0,
) -> dict:
    judge_entry = None
    if faithfulness is not None:
        judge_entry = {
            "faithfulness": faithfulness,
            "answer_relevance": answer_relevance,
            "correctness": correctness,
            "reason": "ok",
        }
    return {
        "id": "x",
        "question": "q",
        "answerable": answerable,
        "hit_at_k": hit,
        "top1_correct": top1_correct,
        "top1_distance": 0.2,
        "top1_source": "a.pdf",
        "top1_page": 1,
        "gate_refused": refused,
        "refused": refused,
        "refusal_reason": "distance_threshold" if refused else None,
        "answer": "I don't know." if refused else "answer [a.pdf, p. 1]",
        "citations": [{"source": "a.pdf", "page": 1}] * valid_citations,
        "invalid_citations": [{"source": "b.pdf", "page": 2}] * invalid_citations,
        "judge": judge_entry,
        "latency": {"total_seconds": latency, "llm_seconds": llm_latency},
        "tokens": {"input": tokens_in, "output": tokens_out},
        "cost_usd": cost,
    }


class RunEvalHelpersTest(absl.testing.absltest.TestCase):
    def test_parse_sizes_uses_overlap_ratio(self) -> None:
        specs = run_eval._parse_sizes("300,400,500", 0.15)

        self.assertEqual(
            [(spec.chunk_size, spec.overlap) for spec in specs],
            [(300, 45), (400, 60), (500, 75)],
        )

    def test_parse_sizes_rejects_invalid_input(self) -> None:
        with self.assertRaises(ValueError):
            run_eval._parse_sizes("", 0.15)
        with self.assertRaises(ValueError):
            run_eval._parse_sizes("300", 1.0)
        with self.assertRaises(ValueError):
            run_eval._parse_sizes("-1", 0.15)

    def test_aggregate_computes_rates_means_and_counts(self) -> None:
        records = [
            _record(True, hit=True, top1_correct=True, faithfulness=5, answer_relevance=4, correctness=4),
            _record(True, hit=False, refused=True, valid_citations=0),
            _record(False, refused=True, valid_citations=0),
            _record(False),
        ]
        records[3]["refused"] = False
        records[3]["gate_refused"] = False
        records[3]["refusal_reason"] = None

        aggregate = run_eval._aggregate(records)

        self.assertEqual(aggregate["answerable_total"], 2)
        self.assertEqual(aggregate["answered_answerable"], 1)
        self.assertEqual(aggregate["false_refusals"], 1)
        self.assertEqual(aggregate["out_of_scope_refused"], 1)
        self.assertAlmostEqual(aggregate["hit_at_k_rate"], 0.5)
        self.assertAlmostEqual(aggregate["top1_rate"], 0.5)
        self.assertEqual(aggregate["judged_count"], 1)
        self.assertAlmostEqual(aggregate["faithfulness_mean"], 5.0)
        self.assertAlmostEqual(aggregate["answer_relevance_mean"], 4.0)
        self.assertEqual((aggregate["valid_citations"], aggregate["invalid_citations"]), (1, 0))
        self.assertEqual(aggregate["mean_total_latency_seconds"], 1.0)

    def test_recommend_prefers_higher_hit_then_faithfulness(self) -> None:
        def aggregate(hit: float, faithfulness: float, relevance: float) -> dict:
            return {
                "hit_at_k_rate": hit,
                "faithfulness_mean": faithfulness,
                "answer_relevance_mean": relevance,
                "false_refusals": 0,
                "mean_input_tokens": 1000,
                "mean_total_latency_seconds": 1.0,
            }

        payload = {
            "configs": {
                "300": {"aggregate": aggregate(0.6, 5.0, 5.0)},
                "400": {"aggregate": aggregate(0.7, 4.0, 4.0)},
                "500": {"aggregate": aggregate(0.7, 4.5, 4.0)},
            }
        }

        self.assertEqual(run_eval._recommend(payload), "500")


if __name__ == "__main__":
    absl.testing.absltest.main()
