"""Unit tests for eval/metrics.py.

Verifies TREC Clinical Trials ranking metrics (precision, recall, nDCG,
eligible-above-excluded rate, and multi-patient aggregation) using pure Python.
"""
import math
import unittest

from eval.metrics import (
    ELIGIBLE,
    EXCLUDED,
    ConfigScore,
    Labels,
    eligible_first_rate,
    ndcg_at,
    precision_at,
    recall_at,
    score_config,
)


class TestPointMetrics(unittest.TestCase):
    """Tests for single-patient ranking metrics."""

    def setUp(self) -> None:
        """Create a small reusable set of patient relevance judgments."""
        self.labels: Labels = {
            "NCT1": ELIGIBLE,
            "NCT2": ELIGIBLE,
            "NCT3": EXCLUDED,
            "NCT4": 0,
        }

    def test_precision_and_recall_at_k(self) -> None:
        """Precision and recall count only ELIGIBLE (label 2) trials within top k."""
        ranking: list[str] = ["NCT1", "NCT3", "NCT_UNJUDGED", "NCT2"]

        # Top 2 has 1 eligible (NCT1) out of 2 slots -> P@2 = 0.5, Recall@2 = 1/2 = 0.5
        self.assertAlmostEqual(precision_at(ranking, self.labels, k=2), 0.5, places=6)
        self.assertAlmostEqual(recall_at(ranking, self.labels, k=2), 0.5, places=6)

        # Top 4 has both eligible trials -> P@4 = 2/4 = 0.5, Recall@4 = 2/2 = 1.0
        self.assertAlmostEqual(precision_at(ranking, self.labels, k=4), 0.5, places=6)
        self.assertAlmostEqual(recall_at(ranking, self.labels, k=4), 1.0, places=6)

    def test_eligible_first_rate(self) -> None:
        """Measures the fraction of (eligible, excluded) pairs ranked in the right order."""
        # All eligible trials appear before excluded -> 1.0
        perfect_rate: float | None = eligible_first_rate(
            ["NCT1", "NCT2", "NCT3"], self.labels
        )
        self.assertEqual(perfect_rate, 1.0)

        # Excluded appears before all eligible -> 0.0
        inverted_rate: float | None = eligible_first_rate(
            ["NCT3", "NCT1", "NCT2"], self.labels
        )
        self.assertEqual(inverted_rate, 0.0)

        # One eligible before NCT3 and one after -> 1/2 = 0.5
        mixed_rate: float | None = eligible_first_rate(
            ["NCT1", "NCT3", "NCT2"], self.labels
        )
        self.assertEqual(mixed_rate, 0.5)

        # No excluded trial in the ranking means no comparable pair -> None
        no_pair_rate: float | None = eligible_first_rate(["NCT1", "NCT2"], self.labels)
        self.assertIsNone(no_pair_rate)

    def test_ndcg_at_k(self) -> None:
        """Perfect ordering scores 1.0, unjudged scores 0.0, and higher labels rank better."""
        perfect_ranking: list[str] = ["NCT1", "NCT2", "NCT3", "NCT4"]
        worse_ranking: list[str] = ["NCT3", "NCT4", "NCT1", "NCT2"]
        unjudged_ranking: list[str] = ["NCT_A", "NCT_B", "NCT_C"]

        perfect_ndcg: float = ndcg_at(perfect_ranking, self.labels, k=4)
        worse_ndcg: float = ndcg_at(worse_ranking, self.labels, k=4)
        unjudged_ndcg: float = ndcg_at(unjudged_ranking, self.labels, k=3)

        self.assertAlmostEqual(perfect_ndcg, 1.0, places=6)
        self.assertAlmostEqual(unjudged_ndcg, 0.0, places=6)
        self.assertGreater(perfect_ndcg, worse_ndcg)


class TestScoreConfig(unittest.TestCase):
    """Tests for aggregating metrics across multiple patients."""

    def test_baseline_and_paired_gain(self) -> None:
        """Comparing two configs computes positive paired nDCG gain when the second improves."""
        labels_by_patient: dict[str, Labels] = {
            "P1": {"A": ELIGIBLE, "B": EXCLUDED},
            "P2": {"C": ELIGIBLE, "D": EXCLUDED},
        }
        baseline_rankings: dict[str, list[str]] = {
            "P1": ["B", "A"],
            "P2": ["D", "C"],
        }
        improved_rankings: dict[str, list[str]] = {
            "P1": ["A", "B"],
            "P2": ["C", "D"],
        }
        times_ms: list[float] = [100.0, 200.0]

        baseline_score: ConfigScore = score_config(
            config="baseline",
            rankings=baseline_rankings,
            labels=labels_by_patient,
            times_ms=times_ms,
            baseline=None,
        )
        improved_score: ConfigScore = score_config(
            config="improved",
            rankings=improved_rankings,
            labels=labels_by_patient,
            times_ms=times_ms,
            baseline=baseline_score,
        )

        self.assertAlmostEqual(baseline_score.gain, 0.0, places=6)
        self.assertAlmostEqual(baseline_score.eligible_first, 0.0, places=6)
        self.assertAlmostEqual(improved_score.ndcg_at_10, 1.0, places=6)
        self.assertAlmostEqual(improved_score.eligible_first, 1.0, places=6)
        self.assertGreater(improved_score.gain, 0.0)

    def test_nan_when_no_eligible_excluded_pairs_exist(self) -> None:
        """eligible_first is NaN (not 0.0) when no patient has both eligible and excluded trials."""
        labels_by_patient: dict[str, Labels] = {
            "P1": {"A": ELIGIBLE},
            "P2": {"B": ELIGIBLE},
        }
        rankings: dict[str, list[str]] = {
            "P1": ["A"],
            "P2": ["B"],
        }

        score: ConfigScore = score_config(
            config="eligible_only",
            rankings=rankings,
            labels=labels_by_patient,
            times_ms=[50.0, 60.0],
            baseline=None,
        )

        self.assertTrue(math.isnan(score.eligible_first))


if __name__ == "__main__":
    unittest.main()
