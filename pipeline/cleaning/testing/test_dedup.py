"""Unit tests for cleaning.dedup."""
import unittest

import pandas as pd

from pipeline.cleaning import (dedupe_311_exact, dedupe_311_same_day, dedupe_businesses, dedupe_reviews_exact,
                               remap_reviews)


# Function to build typed 311 requests
def typed_requests(rows):
    """
    Description:
    - Requests with integer IDs, UTC datetimes and float coordinates.

    Input arguments:
        rows (list[tuple]): (service_request_id, service_name, service_type, latitude, longitude, requested_datetime).

    Return:
        pandas.DataFrame: the requests.
    """
    table = pd.DataFrame(rows, columns=["service_request_id", "service_name", "service_type", "latitude", "longitude",
                                        "requested_datetime"])
    return table.assign(requested_datetime=pd.to_datetime(table["requested_datetime"], utc=True))


# Function to build businesses and their duplicate keys
def businesses(rows):
    """
    Description:
    - Businesses and the matching key view (name, address, zip_code).

    Input arguments:
        rows (list[tuple]): (business_id, name, address, zip_code, latitude, longitude, is_open, review_count).

    Return:
        tuple: (businesses, keys).
    """
    table = pd.DataFrame(rows, columns=["business_id", "name", "address", "zip_code", "latitude", "longitude",
                                        "is_open", "review_count"])
    return table, table[["name", "address", "zip_code"]]


class TestExact311(unittest.TestCase):
    """Exact 311 copies."""

    def test_copy_removed_smallest_id_kept(self):
        """Rows equal except their IDs -> one kept, ID 9 rather than 10 (integer order); order kept."""
        table = pd.DataFrame({"object_id": ["1", "2", "3"], "service_request_id": ["10", "7", "9"],
                              "status": ["Open", "Closed", "Open"]})
        self.assertEqual(dedupe_311_exact(table)["service_request_id"].tolist(), ["7", "9"])

    def test_repeated_index_rejected(self):
        """Two rows sharing one index label -> ValueError."""
        table = pd.DataFrame({"object_id": ["1", "2"], "service_request_id": ["7", "8"], "status": ["Open", "Open"]},
                             index=[0, 0])
        with self.assertRaises(ValueError):
            dedupe_311_exact(table)

    def test_large_ids_compared_exactly(self):
        """IDs 2**53 + 3 and 2**53 + 1 on copies -> 2**53 + 1 kept (no float rounding)."""
        table = pd.DataFrame({"object_id": ["1", "2"], "service_request_id": ["9007199254740995", "9007199254740993"],
                              "status": ["Open", "Open"]})
        self.assertEqual(dedupe_311_exact(table)["service_request_id"].tolist(), ["9007199254740993"])

    def test_row_order_does_not_change_result(self):
        """Reversed rows -> the same kept IDs."""
        table = pd.DataFrame({"object_id": ["1", "2", "3"], "service_request_id": ["10", "7", "9"],
                              "status": ["Open", "Closed", "Open"]})
        self.assertEqual(sorted(dedupe_311_exact(table.iloc[::-1])["service_request_id"]), ["7", "9"])


class TestSameDay311(unittest.TestCase):
    """Repeated reports of one issue, place and local day."""

    def test_same_local_day_merged_earliest_kept(self):
        """Same issue and point on one local day -> earliest kept; next local day kept separately."""
        table = typed_requests([(1, "sanitation", "dumping", 39.95, -75.16, "2025-03-01T18:00:00Z"),
                                (2, "sanitation", "dumping", 39.95, -75.16, "2025-03-01T14:00:00Z"),
                                (3, "sanitation", "dumping", 39.95, -75.16, "2025-03-02T14:00:00Z")])
        self.assertEqual(dedupe_311_same_day(table, "America/New_York")["service_request_id"].tolist(), [2, 3])

    def test_same_time_smallest_id_kept(self):
        """Same issue, point and time -> the smallest service_request_id kept."""
        table = typed_requests([(5, "sanitation", "dumping", 39.95, -75.16, "2025-03-01T14:00:00Z"),
                                (3, "sanitation", "dumping", 39.95, -75.16, "2025-03-01T14:00:00Z")])
        self.assertEqual(dedupe_311_same_day(table, "America/New_York")["service_request_id"].tolist(), [3])

    def test_local_midnight_splits_utc_day(self):
        """01:00 and 06:00 UTC on one UTC day fall on two New York days -> both kept."""
        table = typed_requests([(1, "sanitation", "dumping", 39.95, -75.16, "2025-03-02T01:00:00Z"),
                                (2, "sanitation", "dumping", 39.95, -75.16, "2025-03-02T06:00:00Z")])
        self.assertEqual(len(dedupe_311_same_day(table, "America/New_York")), 2)

    def test_excluded_rows_never_grouped(self):
        """Information requests, blank types and rows without a point -> all kept."""
        table = typed_requests([(1, "information request", "info", 39.95, -75.16, "2025-03-01T14:00:00Z"),
                                (2, "information request", "info", 39.95, -75.16, "2025-03-01T15:00:00Z"),
                                (3, "sanitation", "", 39.95, -75.16, "2025-03-01T14:00:00Z"),
                                (4, "sanitation", "", 39.95, -75.16, "2025-03-01T15:00:00Z"),
                                (5, "sanitation", "dumping", None, None, "2025-03-01T14:00:00Z"),
                                (6, "sanitation", "dumping", None, None, "2025-03-01T15:00:00Z")])
        self.assertEqual(len(dedupe_311_same_day(table, "America/New_York")), 6)


class TestDuplicateListings(unittest.TestCase):
    """Duplicate Yelp listings."""

    def test_group_within_spread_merged(self):
        """Same name, address, ZIP about 11 m apart -> open listing kept, closed one mapped to it."""
        table, keys = businesses([("b1", "Cafe", "1 Main St", "19103", 39.95, -75.16, 0, 50),
                                  ("b2", "Cafe", "1 Main St", "19103", 39.9501, -75.16, 1, 5)])
        kept, id_map = dedupe_businesses(table, keys, 100)
        self.assertEqual((kept["business_id"].tolist(), id_map), (["b2"], {"b1": "b2"}))

    def test_ties_use_review_count_then_id(self):
        """Both open -> more reviews kept; equal reviews -> smallest business_id kept."""
        table, keys = businesses([("b2", "Cafe", "1 Main St", "19103", 39.95, -75.16, 1, 9),
                                  ("b1", "Cafe", "1 Main St", "19103", 39.95, -75.16, 1, 9),
                                  ("b3", "Shop", "2 Main St", "19103", 39.95, -75.16, 1, 1),
                                  ("b4", "Shop", "2 Main St", "19103", 39.95, -75.16, 1, 7)])
        _, id_map = dedupe_businesses(table, keys, 100)
        self.assertEqual(id_map, {"b2": "b1", "b3": "b4"})

    def test_groups_not_merged(self):
        """Spread above 100 m, a member without a point, or a missing address -> nothing merged."""
        cases = [[("b1", "Cafe", "1 Main St", "19103", 39.95, -75.16, 1, 1),
                  ("b2", "Cafe", "1 Main St", "19103", 39.952, -75.16, 1, 1)],
                 [("b1", "Cafe", "1 Main St", "19103", 39.95, -75.16, 1, 1),
                  ("b2", "Cafe", "1 Main St", "19103", None, None, 1, 1)],
                 [("b1", "Cafe", "", "19103", 39.95, -75.16, 1, 1),
                  ("b2", "Cafe", "", "19103", 39.95, -75.16, 1, 1)],
                 [("b1", "Cafe", "-", "19103", 39.95, -75.16, 1, 1),
                  ("b2", "Cafe", "-", "19103", 39.95, -75.16, 1, 1)]]
        for rows in cases:
            table, keys = businesses(rows)
            kept, id_map = dedupe_businesses(table, keys, 100)
            self.assertEqual((len(kept), id_map), (2, {}))

    def test_keys_of_removed_businesses_ignored(self):
        """A key row whose business was removed earlier -> ignored; the remaining pair is merged."""
        table, keys = businesses([("b1", "Cafe", "1 Main St", "19103", 39.95, -75.16, 0, 50),
                                  ("b2", "Cafe", "1 Main St", "19103", 39.9501, -75.16, 1, 5),
                                  ("b3", "Cafe", "1 Main St", "19103", 40.10, -75.16, 1, 1)])
        kept, id_map = dedupe_businesses(table.iloc[:2], keys, 100)
        self.assertEqual((kept["business_id"].tolist(), id_map), (["b2"], {"b1": "b2"}))


class TestReviews(unittest.TestCase):
    """Exact review copies and relinking."""

    def test_exact_copy_removed_smallest_id_kept(self):
        """Equal except review_id -> r1 kept; a different business_id or text is not a copy."""
        reviews = pd.DataFrame({"review_id": ["r2", "r1", "r3", "r4"], "business_id": ["b1", "b1", "b2", "b1"],
                                "text": ["good", "good", "good", "bad"]})
        self.assertEqual(dedupe_reviews_exact(reviews)["review_id"].tolist(), ["r1", "r3", "r4"])

    def test_remap_changes_only_business_id(self):
        """b1 mapped to b2 -> its reviews point to b2; other columns unchanged."""
        reviews = pd.DataFrame({"review_id": ["r1", "r2"], "business_id": ["b1", "b3"], "text": ["a", "b"]})
        remapped = remap_reviews(reviews, {"b1": "b2"})
        self.assertEqual(remapped["business_id"].tolist(), ["b2", "b3"])
        pd.testing.assert_frame_equal(remapped.drop(columns="business_id"), reviews.drop(columns="business_id"))


if __name__ == "__main__":
    unittest.main()
