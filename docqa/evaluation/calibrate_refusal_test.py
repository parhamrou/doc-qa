import absl.testing.absltest

from docqa.evaluation import questions, refusal_metrics


def _score(question_id: str, answerable: bool, distance: float | None) -> refusal_metrics.QuestionScore:
    return refusal_metrics.QuestionScore(
        question=questions.EvalQuestion(
            id=question_id,
            question="q",
            answer="a" if answerable else None,
            answerable=answerable,
            source="s.pdf" if answerable else None,
            page=1 if answerable else None,
        ),
        top1_distance=distance,
        top1_source="s.pdf",
        top1_page=1,
        hit_at_k=True if answerable else None,
    )


class ThresholdMetricsTest(absl.testing.absltest.TestCase):
    def test_counts_false_refusals_and_out_of_scope_refusals_at_boundary(self) -> None:
        scores = [
            _score("a1", True, 0.2),
            _score("a2", True, 0.3),
            _score("u1", False, 0.4),
            _score("u2", False, 0.5),
        ]

        metrics = refusal_metrics.threshold_metrics(scores, 0.3)

        self.assertEqual(metrics.false_refusals, 0)
        self.assertEqual(metrics.unanswerable_refused, 2)
        self.assertAlmostEqual(metrics.balanced_accuracy, 1.0)

    def test_none_distance_counts_as_refused_and_strictly_above_threshold(self) -> None:
        scores = [
            _score("a1", True, 0.31),
            _score("a2", True, None),
            _score("u1", False, 0.30),
        ]

        metrics = refusal_metrics.threshold_metrics(scores, 0.30)

        self.assertEqual(metrics.false_refusals, 2)
        self.assertEqual(metrics.unanswerable_refused, 0)
        self.assertAlmostEqual(metrics.balanced_accuracy, 0.0)

    def test_choose_threshold_prefers_higher_balanced_accuracy(self) -> None:
        metrics_list = [
            refusal_metrics.ThresholdMetrics(0.30, 20, 3, 10, 7, 0.775),
            refusal_metrics.ThresholdMetrics(0.35, 20, 0, 10, 7, 0.850),
            refusal_metrics.ThresholdMetrics(0.40, 20, 0, 10, 6, 0.800),
        ]

        best = refusal_metrics.choose_threshold(metrics_list)

        self.assertEqual(best.threshold, 0.35)

    def test_choose_threshold_requires_metrics(self) -> None:
        with self.assertRaises(ValueError):
            refusal_metrics.choose_threshold([])


if __name__ == "__main__":
    absl.testing.absltest.main()
