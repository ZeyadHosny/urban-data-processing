"""Unit tests for analysis.group_type_shares."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from pipeline.analysis import group_type_shares, heatmap_row_order, load_heatmap_types

VALID_TYPES = pd.Series(["abandoned vehicle", "graffiti removal", "rubbish collection"])


# Function to write a heatmap type file
def write_types(folder, lines):
    """
    Description:
    - Write the lines as a CSV file in the folder.

    Input arguments:
        folder (str): Temporary folder.
        lines (list[str]): File lines, header included, e.g. ["complaint_type", "graffiti removal"].

    Return:
        Path: the written file.
    """
    path = Path(folder) / "types.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class TestLoadHeatmapTypes(unittest.TestCase):
    """Validation of the heatmap type file."""

    def test_valid_file(self):
        """Two cleaned types -> both, in file order; None skips the type check."""
        with tempfile.TemporaryDirectory() as folder:
            path = write_types(folder, ["complaint_type", "rubbish collection", "graffiti removal"])
            self.assertEqual(load_heatmap_types(path, VALID_TYPES), ["rubbish collection", "graffiti removal"])
            self.assertEqual(load_heatmap_types(write_types(folder, ["complaint_type", "x"])), ["x"])

    def test_invalid_files_rejected(self):
        """Wrong or extra header, no entry, blank entry or line, repeated or unknown type -> ValueError."""
        cases = [["type", "graffiti removal"], ["complaint_type,note", "graffiti removal,x"], ["complaint_type"],
                 ["complaint_type", " "], ["complaint_type", "graffiti removal", "", "rubbish collection"],
                 ["complaint_type", "graffiti removal", "graffiti removal"], ["complaint_type", "noise"]]
        with tempfile.TemporaryDirectory() as folder:
            for lines in cases:
                with self.assertRaises(ValueError):
                    load_heatmap_types(write_types(folder, lines), VALID_TYPES)


class TestGroupTypeShares(unittest.TestCase):
    """Shares of complaint types near each category group."""

    def setUp(self):
        self.complaints = pd.DataFrame({"service_request_id": pd.array([1, 2, 3], dtype="Int64"),
                                        "service_type": ["graffiti removal", "rubbish collection",
                                                         "graffiti removal"]})
        self.businesses = pd.DataFrame({"business_id": ["b1", "b2", "b3", "b5"],
                                        "category_groups": [["food", "restaurants"], ["food"], ["shopping"],
                                                            ["food"]]})
        self.links = pd.DataFrame({"service_request_id": pd.array([1, 1, 2, 3, 4], dtype="Int64"),
                                   "business_id": ["b1", "b2", "b2", "b4", "b1"]})

    def test_denominators_with_overlap(self):
        """Complaint 1 near b1 and b2, unlinked b5 in food -> once per group, food 3 businesses, unknown ends out."""
        shares = group_type_shares(self.complaints, self.businesses, self.links)
        self.assertEqual(shares.values.tolist(), [["food", 3, 2, "graffiti removal", 1, 0.5],
                                                  ["food", 3, 2, "rubbish collection", 1, 0.5],
                                                  ["restaurants", 1, 1, "graffiti removal", 1, 1.0]])
        self.assertEqual(list(shares.columns), ["category_group", "group_business_count", "group_complaint_count",
                                                "service_type", "complaint_count", "share"])

    def test_row_order_and_inputs(self):
        """Reversed input rows -> the same table; the inputs are unchanged."""
        before = [table.copy(deep=True) for table in (self.complaints, self.businesses, self.links)]
        shares = group_type_shares(self.complaints, self.businesses, self.links)
        reversed_shares = group_type_shares(self.complaints.iloc[::-1], self.businesses.iloc[::-1],
                                            self.links.iloc[::-1])
        pd.testing.assert_frame_equal(reversed_shares, shares)
        for table, copy in zip((self.complaints, self.businesses, self.links), before):
            pd.testing.assert_frame_equal(table, copy)

    def test_heatmap_row_order(self):
        """Matched complaints graffiti 1, rubbish 1, abandoned 0 -> graffiti, rubbish (tie alphabetical), abandoned."""
        order = heatmap_row_order(self.complaints, self.businesses, self.links,
                                  ["rubbish collection", "abandoned vehicle", "graffiti removal"])
        self.assertEqual(order, [("graffiti removal", 1), ("rubbish collection", 1), ("abandoned vehicle", 0)])


if __name__ == "__main__":
    unittest.main()
