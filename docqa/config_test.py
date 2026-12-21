import absl.testing.absltest

from docqa import config


class ConfigTest(absl.testing.absltest.TestCase):
    def test_resolve_retrieval_mode_defaults_normalizes_and_rejects_unknown(self) -> None:
        self.assertEqual(config.resolve_retrieval_mode(None), config.DEFAULT_RETRIEVAL_MODE)
        self.assertEqual(config.resolve_retrieval_mode("  HYBRID_RERANK "), "hybrid_rerank")
        with self.assertRaises(ValueError):
            config.resolve_retrieval_mode("bm25")

    def test_resolve_score_threshold_uses_override_or_mode_default(self) -> None:
        self.assertEqual(config.resolve_score_threshold("dense", None), config.DEFAULT_SCORE_THRESHOLDS["dense"])
        self.assertEqual(config.resolve_score_threshold("dense", " 0.55 "), 0.55)
        self.assertEqual(config.resolve_score_threshold("hybrid", ""), config.DEFAULT_SCORE_THRESHOLDS["hybrid"])
        with self.assertRaises(ValueError):
            config.resolve_score_threshold("dense", "not-a-number")
        with self.assertRaises(ValueError):
            config.resolve_score_threshold("unknown", None)


if __name__ == "__main__":
    absl.testing.absltest.main()
