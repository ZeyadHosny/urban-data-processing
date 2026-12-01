"""Unit tests for cleaning.scope."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from pipeline.cleaning import filter_philadelphia, read_reviews_for, remove_non_complaints


# Function to write reviews as a JSON-lines file
def write_reviews(folder, business_ids):
    """
    Description:
    - One review per business_id, with review_id r0, r1, ...

    Input arguments:
        folder (str): Temporary folder.
        business_ids (list[str]): business_id of each review, e.g. ["b1", "b2"].

    Return:
        Path: the written file.
    """
    path = Path(folder) / "review.json"
    pd.DataFrame({"review_id": [f"r{i}" for i in range(len(business_ids))], "business_id": business_ids,
                  "stars": 5.0, "date": "2020-01-01 10:00:00"}).to_json(path, orient="records", lines=True)
    return path


class TestFilterPhiladelphia(unittest.TestCase):
    """Study-area rule: state PA and a 5-digit ZIP starting with 191."""

    def test_keeps_pa_and_191_zip_in_order(self):
        """PA 19103, PA " 19104 ", other state, prefix, length, blank, missing ZIP -> the first two kept."""
        business = pd.DataFrame({
            "business_id": ["a", "b", "c", "d", "e", "f", "g"],
            "state": ["PA", "PA", "PA", "NJ", "PA", "PA", "PA"],
            "zip_code": ["19103", " 19104 ", "19019", "19103", "19103-1234", "", None],
        })
        self.assertEqual(filter_philadelphia(business)["business_id"].tolist(), ["a", "b"])

    def test_original_zip_kept(self):
        """ZIP " 19104 " -> kept as read, not trimmed."""
        business = pd.DataFrame({"business_id": ["b"], "state": ["PA"], "zip_code": [" 19104 "]})
        self.assertEqual(filter_philadelphia(business)["zip_code"].tolist(), [" 19104 "])


class TestRemoveNonComplaints(unittest.TestCase):
    """311 requests that are not complaints."""

    def test_listed_names_and_types_removed(self):
        """Information request name or "service not needed" type -> removed once; other rows kept in order."""
        requests = pd.DataFrame({"service_name": ["graffiti removal", "information request", "street defect",
                                                  "information request", "graffiti removal"],
                                 "service_type": ["graffiti removal", "information request", "service not needed",
                                                  "service not needed", "pothole repair"]}, index=[5, 6, 7, 8, 9])
        before = requests.copy()
        kept = remove_non_complaints(requests, ["information request"], ["service not needed"])
        self.assertEqual(kept.index.tolist(), [5, 9])
        pd.testing.assert_frame_equal(requests, before)


class TestReadReviewsFor(unittest.TestCase):
    """Chunked selection of reviews."""

    def test_keeps_reviews_of_given_businesses(self):
        """5 reviews read in chunks of 2 -> the 3 of b1 and b3 kept, 5 records read, order kept."""
        with tempfile.TemporaryDirectory() as folder:
            path = write_reviews(folder, ["b1", "b2", "b3", "b2", "b1"])
            reviews, records_read = read_reviews_for(path, {"b1", "b3"}, 2)
        self.assertEqual(records_read, 5)
        self.assertEqual(reviews["review_id"].tolist(), ["r0", "r2", "r4"])

    def test_values_kept_as_read(self):
        """Review date "2020-01-01 10:00:00" -> kept as text, no date conversion."""
        with tempfile.TemporaryDirectory() as folder:
            reviews, _ = read_reviews_for(write_reviews(folder, ["b1"]), {"b1"}, 10)
        self.assertEqual(reviews["date"].tolist(), ["2020-01-01 10:00:00"])

    def test_empty_match_keeps_columns(self):
        """No review of the given businesses -> 0 rows, the file's columns."""
        with tempfile.TemporaryDirectory() as folder:
            reviews, records_read = read_reviews_for(write_reviews(folder, ["b1", "b2"]), {"x"}, 1)
        self.assertEqual((len(reviews), records_read), (0, 2))
        self.assertEqual(list(reviews.columns), ["review_id", "business_id", "stars", "date"])


if __name__ == "__main__":
    unittest.main()
