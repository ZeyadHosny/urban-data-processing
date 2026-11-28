"""Unit tests for integration.radius_evidence."""
import math
import unittest

import pandas as pd

from pipeline.common import EARTH_RADIUS_M
from pipeline.integration import normalize_address, radius_evidence

BASE_LAT, BASE_LON = 39.95, -75.16


# Function to build a table of addressed points
def addressed(rows):
    """
    Description:
    - One point per (address, metres north of the base point) pair.

    Input arguments:
        rows (list[tuple]): (address, metres north), e.g. [("1500 Market St", 10)].

    Return:
        pandas.DataFrame: columns address, latitude, longitude.
    """
    return pd.DataFrame({"address": [address for address, _ in rows],
                         "latitude": [BASE_LAT + math.degrees(metres / EARTH_RADIUS_M) for _, metres in rows],
                         "longitude": BASE_LON})


class TestNormalizeAddress(unittest.TestCase):
    """Address form used only for this comparison."""

    def test_uppercase_and_single_spaces(self):
        """"1500 Market St.", " n. 5th-st ", "--" -> "1500 MARKET ST", "N 5TH ST", ""."""
        self.assertEqual(normalize_address(pd.Series(["1500 Market St.", " n. 5th-st ", "--"])).tolist(),
                         ["1500 MARKET ST", "N 5TH ST", ""])


class TestRadiusEvidence(unittest.TestCase):
    """Same-address distances and Strategy A coverage per radius."""

    def test_counts_per_radius(self):
        """Pairs at 10, 20 (one address) and 120 m; links at 10, 20, 120, 180 m -> counts at 25 and 150 m."""
        requests = addressed([("1500 Market St.", 0), ("1500 MARKET ST", 30), ("10 Oak Ave", 1000), ("--", 0)])
        requests["service_request_id"] = [1, 2, 3, 4]
        businesses = addressed([("1500 market st", 10), ("10 OAK AVE", 1120), ("--", 500)])
        links = pd.DataFrame({"service_request_id": [1, 2, 3, 1], "business_id": ["b1", "b1", "b2", "b2"],
                              "distance_m": [10.0, 20.0, 120.0, 180.0]})
        evidence, totals = radius_evidence(requests, businesses, links, [25, 150])
        self.assertEqual(evidence.to_dict("list"), {"radius_m": [25, 150], "same_address_pairs_within": [2, 3],
                                                    "same_addresses_within": [1, 2],
                                                    "complaints_with_business": [2, 3], "spatial_pairs": [2, 3]})
        self.assertEqual(totals, {"pairs": 3, "addresses": 2})


if __name__ == "__main__":
    unittest.main()
