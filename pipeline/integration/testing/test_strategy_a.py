"""Unit tests for integration.strategy_a."""
import math
import unittest

import pandas as pd

from pipeline.common import EARTH_RADIUS_M
from pipeline.integration import match_within

BASE_LAT, BASE_LON = 39.95, -75.16


# Function to give the latitude a distance north of the base point
def north_of_base(metres):
    """
    Description:
    - Latitude metres north of the base point, on its meridian.

    Input arguments:
        metres (float): Distance north, e.g. 150.

    Return:
        float: latitude in degrees.
    """
    return BASE_LAT + math.degrees(metres / EARTH_RADIUS_M)


# Function to build a table of points
def points(id_column, ids, metres_north):
    """
    Description:
    - One point per ID, the given distance north of the base point.

    Input arguments:
        id_column (str): Name of the ID column, e.g. "business_id".
        ids (list): IDs, e.g. ["b1", "b2"].
        metres_north (list[float]): Distance north of the base point per ID.

    Return:
        pandas.DataFrame: columns id_column, latitude, longitude.
    """
    return pd.DataFrame({id_column: ids, "latitude": [north_of_base(metres) for metres in metres_north],
                         "longitude": BASE_LON})


class TestMatchWithin(unittest.TestCase):
    """Every business within the radius of each complaint."""

    def setUp(self):
        self.requests = points("service_request_id", pd.array([11, 12], dtype="Int64"), [0, 5000])
        self.businesses = points("business_id", ["b1", "b2", "b3"], [150, 50, 300])

    def test_one_to_many_in_complaint_then_business_order(self):
        """Businesses at 150, 50 and 300 m, radius 200 -> b1, b2 in business order; the far complaint has none."""
        links = match_within(self.requests, self.businesses, 200, 10)
        self.assertEqual(links[["service_request_id", "business_id"]].values.tolist(), [[11, "b1"], [11, "b2"]])
        self.assertEqual([round(value) for value in links["distance_m"]], [150, 50])
        self.assertEqual(str(links["service_request_id"].dtype), "Int64")

    def test_radius_boundary(self):
        """Businesses at 199.99 and 200.01 m, radius 200 -> only the first linked."""
        businesses = points("business_id", ["in", "out"], [199.99, 200.01])
        self.assertEqual(match_within(self.requests, businesses, 200, 10)["business_id"].tolist(), ["in"])

    def test_batch_size_and_inputs(self):
        """Batches of 1 -> the same links; the input tables are unchanged."""
        before = (self.requests.copy(), self.businesses.copy())
        pd.testing.assert_frame_equal(match_within(self.requests, self.businesses, 200, 1),
                                      match_within(self.requests, self.businesses, 200, 100))
        pd.testing.assert_frame_equal(self.requests, before[0])
        pd.testing.assert_frame_equal(self.businesses, before[1])

    def test_missing_point_rejected(self):
        """A business without a point -> ValueError."""
        businesses = self.businesses.assign(latitude=[None, 39.95, 39.95])
        with self.assertRaises(ValueError):
            match_within(self.requests, businesses, 200, 10)


if __name__ == "__main__":
    unittest.main()
