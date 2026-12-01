"""Unit tests for integration.strategy_c."""
import unittest

import pandas as pd

from pipeline.integration import fit_label_vectorizer, rank_candidates


class TestRankCandidates(unittest.TestCase):
    """Strategy A candidates ranked by category similarity."""

    def setUp(self):
        self.requests = pd.DataFrame({"service_request_id": pd.array([1, 2, 3], dtype="Int64"),
                                      "service_type": ["pothole repair", "noise complaint", "pothole repair"]})
        self.businesses = pd.DataFrame({"business_id": ["b1", "b2", "b3", "b4", "b5"],
                                        "categories": ["auto repair", "auto repair", "pizza", "auto repair",
                                                       "repair"]})
        self.links = pd.DataFrame({"service_request_id": pd.array([1, 1, 1, 1, 1, 2, 3], dtype="Int64"),
                                   "business_id": ["b3", "b1", "b2", "b4", "b5", "b1", "b1"],
                                   "distance_m": [10.0, 50.0, 50.0, 20.0, 90.0, 5.0, 30.0]})
        self.vectorizer = fit_label_vectorizer(["pothole repair", "noise complaint"],
                                               ["auto repair", "pizza", "repair"])

    def test_rank_by_score_distance_then_id(self):
        """Two complaints -> zero scores dropped; repair, auto repair at 20 m, b1, b2; ranks restart at 1."""
        ranked = rank_candidates(self.links, self.requests, self.businesses, self.vectorizer)
        self.assertEqual(ranked[["service_request_id", "business_id", "candidate_rank"]].values.tolist(),
                         [[1, "b1", 3], [1, "b2", 4], [1, "b4", 2], [1, "b5", 1], [3, "b1", 1]])
        self.assertEqual(list(ranked.columns),
                         ["service_request_id", "business_id", "cosine", "distance_m", "candidate_rank"])

    def test_candidates_are_positive_strategy_a_pairs(self):
        """Ranked candidates -> each a Strategy A pair with cosine > 0 and its distance; inputs unchanged."""
        before = self.links.copy()
        ranked = rank_candidates(self.links, self.requests, self.businesses, self.vectorizer)
        merged = ranked.merge(self.links, on=["service_request_id", "business_id"], suffixes=("", "_a"))
        self.assertEqual(len(merged), len(ranked))
        self.assertTrue((merged["distance_m"] == merged["distance_m_a"]).all() and (ranked["cosine"] > 0).all())
        pd.testing.assert_frame_equal(self.links, before)

    def test_unknown_link_rejected(self):
        """A link to an unknown business -> ValueError."""
        links = self.links.assign(business_id=["b9", "b1", "b2", "b4", "b5", "b1", "b1"])
        with self.assertRaises(ValueError):
            rank_candidates(links, self.requests, self.businesses, self.vectorizer)


if __name__ == "__main__":
    unittest.main()
