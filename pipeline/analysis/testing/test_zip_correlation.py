"""Unit tests for analysis.zip_correlation."""
import unittest

import pandas as pd

from pipeline.analysis import zip_correlation


class TestZipCorrelation(unittest.TestCase):
    """Spearman correlation on the shared ZIP codes."""

    def test_known_example(self):
        """Businesses 1-5, complaints 2, 1, 4, 3, 5 (sum of squared rank differences 4) -> rho 0.8, p 0.104, n 5."""
        counts = pd.DataFrame({"zip_code": ["a", "b", "c", "d", "e"],
                               "complaint_count": pd.array([2, 1, 4, 3, 5], dtype="Int64"),
                               "business_count": pd.array([1, 2, 3, 4, 5], dtype="Int64"),
                               "is_in_both_datasets": True})
        result = zip_correlation(counts).iloc[0]
        self.assertEqual((result["method"], result["zip_count"]), ("Spearman", 5))
        self.assertAlmostEqual(result["rho"], 0.8)
        self.assertAlmostEqual(result["p_value_nominal"], 0.104, places=3)

    def test_one_sided_zips_excluded(self):
        """A one-sided ZIP with a missing count -> left out, n 3, rho 1."""
        counts = pd.DataFrame({"zip_code": ["a", "b", "c", "x"],
                               "complaint_count": pd.array([10, 20, 30, 99], dtype="Int64"),
                               "business_count": pd.array([1, 2, 3, None], dtype="Int64"),
                               "is_in_both_datasets": [True, True, True, False]})
        result = zip_correlation(counts).iloc[0]
        self.assertEqual(result["zip_count"], 3)
        self.assertAlmostEqual(result["rho"], 1.0)


if __name__ == "__main__":
    unittest.main()
