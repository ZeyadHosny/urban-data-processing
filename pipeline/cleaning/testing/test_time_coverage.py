"""Unit tests for cleaning.time_coverage."""
import unittest

import pandas as pd

from pipeline.cleaning import time_coverage


# Function to build the three cleaned tables
def tables(review_dates, request_dates):
    """
    Description:
    - Three businesses (one closed), reviews and requests with the given dates.

    Input arguments:
        review_dates (list[str]): Review datetimes without a zone, e.g. ["2020-01-01 10:00:00"].
        request_dates (list[str]): 311 datetimes in UTC, e.g. ["2025-01-01T03:00:00Z"].

    Return:
        tuple: (business, reviews, requests).
    """
    business = pd.DataFrame({"business_id": ["b1", "b2", "b3"], "is_open": [1, 0, 1]})
    reviews = pd.DataFrame({"review_datetime": pd.to_datetime(pd.Series(review_dates, dtype="str"))})
    requests = pd.DataFrame({"requested_datetime": pd.to_datetime(pd.Series(request_dates, dtype="str"), utc=True)})
    return business, reviews, requests


class TestTimeCoverage(unittest.TestCase):
    """Records and date ranges of the cleaned tables."""

    def test_rows_dates_and_closed_count(self):
        """Dates in any order -> first and last date per table, 1 closed business, fixed row order."""
        table = time_coverage(*tables(["2021-05-01 10:00:00", "2005-02-16 08:00:00"],
                                      ["2025-12-31T23:00:00Z", "2025-01-01T03:00:00Z"]))
        self.assertEqual(table["dataset"].tolist(), ["Yelp businesses", "Yelp reviews", "311 requests"])
        self.assertEqual(table["records"].tolist(), [3, 2, 2])
        self.assertEqual(table[["first_date", "last_date"]].iloc[1:].to_numpy().tolist(),
                         [["2005-02-16", "2021-05-01"], ["2025-01-01", "2025-12-31"]])
        self.assertEqual(table.loc[0, "closed_businesses"], 1)
        self.assertTrue(pd.isna(table.loc[0, "first_date"]) and pd.isna(table.loc[1, "closed_businesses"]))

    def test_utc_dates_not_converted(self):
        """03:00 UTC on 1 January -> first date 2025-01-01 (not the New York date of 31 December)."""
        table = time_coverage(*tables(["2020-01-01 10:00:00"], ["2025-01-01T03:00:00Z"]))
        self.assertEqual(table.loc[2, "first_date"], "2025-01-01")

    def test_empty_reviews(self):
        """No reviews -> 0 records and missing dates."""
        table = time_coverage(*tables([], ["2025-01-01T03:00:00Z"]))
        self.assertEqual(table.loc[1, "records"], 0)
        self.assertTrue(pd.isna(table.loc[1, "first_date"]))

    def test_text_or_missing_request_dates_rejected(self):
        """Request dates as text, or a missing request date -> ValueError naming requested_datetime."""
        business, reviews, requests = tables(["2020-01-01 10:00:00"], ["2025-01-01T03:00:00Z", "2025-01-02T03:00:00Z"])
        missing = requests.copy()
        missing.loc[1, "requested_datetime"] = pd.NaT
        for bad in [requests.assign(requested_datetime=["bad", "bad"]), missing]:
            with self.assertRaisesRegex(ValueError, "requested_datetime"):
                time_coverage(business, reviews, bad)

    def test_missing_date_rejected(self):
        """A missing review date -> ValueError naming review_datetime."""
        business, reviews, requests = tables(["2020-01-01 10:00:00", "2020-01-02 10:00:00"], ["2025-01-01T03:00:00Z"])
        reviews.loc[1, "review_datetime"] = pd.NaT
        with self.assertRaisesRegex(ValueError, "review_datetime"):
            time_coverage(business, reviews, requests)


if __name__ == "__main__":
    unittest.main()
