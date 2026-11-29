"""Unit tests for analysis.zip_hotspots."""
import unittest

import pandas as pd

from pipeline.analysis import shared_zips, zip_counts


class TestZipHotspots(unittest.TestCase):
    """Study universe and counts per ZIP code."""

    def setUp(self):
        self.complaints = pd.DataFrame({"zip_code": ["19103", "19103", "19104", "88888", "19105"]})
        self.businesses = pd.DataFrame({"zip_code": ["19103", "19104", "19104", "19176", "19105"]})

    def test_shared_zips(self):
        """Complaint ZIPs 19103-19105, 88888 and business ZIPs 19103-19105, 19176 -> 19103, 19104, 19105."""
        self.assertEqual(shared_zips(self.complaints, self.businesses), ["19103", "19104", "19105"])

    def test_one_sided_counts_stay_missing(self):
        """Counts 2, 1, 1 (tie), one-sided ZIPs -> shared by count then ZIP, one-sided by ZIP, absent side missing."""
        table = zip_counts(self.complaints, self.businesses)
        self.assertEqual(table["zip_code"].tolist(), ["19103", "19104", "19105", "19176", "88888"])
        self.assertEqual(table["complaint_count"].tolist()[:3], [2, 1, 1])
        self.assertEqual(table["business_count"].tolist()[:3], [1, 2, 1])
        self.assertTrue(pd.isna(table.loc[3, "complaint_count"]) and pd.isna(table.loc[4, "business_count"]))
        self.assertEqual(table["is_in_both_datasets"].tolist(), [True, True, True, False, False])

    def test_row_order_and_inputs(self):
        """Reversed input rows -> the same table; the inputs are unchanged."""
        before = (self.complaints.copy(), self.businesses.copy())
        table = zip_counts(self.complaints, self.businesses)
        pd.testing.assert_frame_equal(zip_counts(self.complaints.iloc[::-1], self.businesses.iloc[::-1]), table)
        pd.testing.assert_frame_equal(self.complaints, before[0])
        pd.testing.assert_frame_equal(self.businesses, before[1])


if __name__ == "__main__":
    unittest.main()
