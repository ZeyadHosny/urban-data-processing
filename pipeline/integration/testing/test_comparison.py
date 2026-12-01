"""Unit tests for integration.comparison."""
import unittest

import pandas as pd

from pipeline.integration import compare_strategies, integrate_complaints


class TestComparison(unittest.TestCase):
    """Integrated complaints and the strategy comparison."""

    def setUp(self):
        self.requests = pd.DataFrame({"service_request_id": pd.array([3, 1, 2], dtype="Int64"),
                                      "service_type": ["t1", "t2", "t1"]}, index=[10, 11, 12])
        self.a_links = pd.DataFrame({"service_request_id": pd.array([3, 3, 2], dtype="Int64"),
                                     "business_id": ["b1", "b2", "b1"]})
        self.b_mapping = pd.DataFrame({"service_type": ["t1", "t1"], "category_label": ["x", "y"],
                                       "cosine": [0.5, 0.5]})
        self.c_links = pd.DataFrame({"service_request_id": pd.array([3], dtype="Int64"), "business_id": ["b2"]})

    def test_counts_and_flags_per_complaint(self):
        """Complaints 3, 1, 2 -> A counts 2, 0, 1; B counts 2, 0, 2 through the type; C counts 1, 0, 0."""
        integrated = integrate_complaints(self.requests, self.a_links, self.b_mapping, self.c_links)
        self.assertEqual(integrated["a_business_count"].tolist(), [2, 0, 1])
        self.assertEqual(integrated["b_label_count"].tolist(), [2, 0, 2])
        self.assertEqual(integrated["c_candidate_count"].tolist(), [1, 0, 0])
        for strategy, count in [("a", "a_business_count"), ("b", "b_label_count"), ("c", "c_candidate_count")]:
            self.assertTrue((integrated[f"is_matched_{strategy}"] == (integrated[count] > 0)).all())

    def test_every_complaint_once_in_order(self):
        """Requests -> same complaints, index and order, six columns appended in order; input unchanged."""
        before = self.requests.copy()
        integrated = integrate_complaints(self.requests, self.a_links, self.b_mapping, self.c_links)
        pd.testing.assert_frame_equal(integrated[list(self.requests.columns)], before)
        self.assertEqual(list(integrated.columns)[2:], ["is_matched_a", "a_business_count", "is_matched_b",
                                                        "b_label_count", "is_matched_c", "c_candidate_count"])
        pd.testing.assert_frame_equal(self.requests, before)

    def test_compare_strategies(self):
        """Matched complaints A 2, B 2, C 1 of 3 -> 66.7, 66.7, 33.3 percent; output rows 3, 2, 1."""
        integrated = integrate_complaints(self.requests, self.a_links, self.b_mapping, self.c_links)
        table = compare_strategies(integrated, self.a_links, self.b_mapping, self.c_links, 200)
        self.assertEqual(table["strategy"].tolist(), ["A", "B", "C"])
        self.assertEqual(table["matched_complaint_count"].tolist(), [2, 2, 1])
        self.assertEqual(table["matched_percent"].tolist(), [66.7, 66.7, 33.3])
        self.assertEqual(table["output_row_count"].tolist(), [3, 2, 1])
        self.assertIn("200 m", table["method"].iloc[0])


if __name__ == "__main__":
    unittest.main()
