"""Unit tests for analysis.cell_density."""
import math
import unittest

import numpy as np
import pandas as pd

from pipeline.analysis import cell_area_km2, cell_counts, density_correlation, plot_complaint_hexbin
from pipeline.common import EARTH_RADIUS_M

LAT = 39.95
LON = -75.16


# Function to give the longitude a number of metres east of the reference point
def lon_east(metres):
    """
    Description:
    - Longitude metres east of (LAT, LON) in the local metre frame scaled at LAT.

    Input arguments:
        metres (float): Distance east in metres, e.g. 2000.

    Return:
        float: longitude in degrees.
    """
    return LON + math.degrees(metres / (EARTH_RADIUS_M * math.cos(math.radians(LAT))))


# Function to build a table of points
def points(lons):
    """
    Description:
    - Points on the latitude LAT at the given longitudes.

    Input arguments:
        lons (list[float]): Longitudes in degrees.

    Return:
        pandas.DataFrame: columns latitude, longitude.
    """
    return pd.DataFrame({"latitude": [LAT] * len(lons), "longitude": lons}, dtype=float)


class TestCellCounts(unittest.TestCase):
    """Complaints and businesses per hexagonal cell."""

    def setUp(self):
        """Cells 0 m, 2 km and 4 km east: 3 complaints + 1 business, 2 complaints, 1 business; empty cells between."""
        self.complaints = points([LON] * 3 + [lon_east(2000)] * 2)
        self.businesses = points([LON, lon_east(4000)])

    def test_counts_per_cell_and_density(self):
        """Three occupied cells -> counts (3, 1), (2, 0), (0, 1); density = businesses / cell area."""
        cells = cell_counts(self.complaints, self.businesses, 400).sort_values("x_m")
        self.assertEqual(cells["complaint_count"].tolist(), [3, 2, 0])
        self.assertEqual(cells["business_count"].tolist(), [1, 0, 1])
        np.testing.assert_allclose(cells["business_density_per_km2"], np.array([1, 0, 1]) / cell_area_km2(400))

    def test_empty_cells_left_out_and_totals_kept(self):
        """Empty cells between the points -> left out; counts add up to 5 complaints and 2 businesses."""
        cells = cell_counts(self.complaints, self.businesses, 400)
        self.assertEqual(len(cells), 3)
        self.assertEqual((cells["complaint_count"].sum(), cells["business_count"].sum()), (5, 2))

    def test_point_between_two_cells_counted_once(self):
        """A complaint half-way between two cell centres -> counted once (2 complaints in total)."""
        cells = cell_counts(points([LON, lon_east(200)]), points([LON]), 400)
        self.assertEqual(cells["complaint_count"].sum(), 2)

    def test_points_either_side_of_a_boundary(self):
        """Complaints 199 m and 201 m east of a business -> cells centred at 0 m (with it) and 400 m."""
        cells = cell_counts(points([lon_east(199), lon_east(201)]), points([LON]), 400)
        by_centre = {(round(x), round(y)): (complaint, business) for x, y, complaint, business
                     in zip(cells["x_m"], cells["y_m"], cells["complaint_count"], cells["business_count"])}
        self.assertEqual(by_centre, {(0, 0): (1, 1), (400, 0): (1, 0)})

    def test_same_cells_as_the_complaint_map(self):
        """Businesses inside the complaints' extent -> the map's cells, matched by centre, with its complaint counts."""
        complaints = pd.DataFrame({"latitude": [39.95, 39.95, 39.96, 39.97, 39.98],
                                   "longitude": [-75.16, -75.16, -75.15, -75.14, -75.13]})
        businesses = pd.DataFrame({"latitude": [39.955, 39.97], "longitude": [-75.155, -75.135]})
        cells = cell_counts(complaints, businesses, 400)
        cells = cells[cells["complaint_count"] > 0]
        fig, map_counts = plot_complaint_hexbin(complaints.assign(zip_code="19103"), 400, 1)
        map_centres = fig.axes[0].collections[0].get_offsets() * 1000
        expected = {(round(x, 1), round(y, 1)): int(count) for (x, y), count in zip(map_centres, map_counts)}
        actual = {(round(x, 1), round(y, 1)): int(count)
                  for x, y, count in zip(cells["x_m"], cells["y_m"], cells["complaint_count"])}
        self.assertEqual(actual, expected)

    def test_one_empty_table_allowed_both_rejected(self):
        """No businesses -> complaint cells only; no complaints and no businesses -> ValueError."""
        cells = cell_counts(self.complaints, points([]), 400)
        self.assertEqual((cells["complaint_count"].sum(), cells["business_count"].sum()), (5, 0))
        with self.assertRaises(ValueError):
            cell_counts(points([]), points([]), 400)

    def test_missing_coordinate_rejected(self):
        """A complaint without a longitude -> ValueError."""
        with self.assertRaises(ValueError):
            cell_counts(points([LON, np.nan]), points([LON]), 400)

    def test_inputs_unchanged(self):
        """Complaint and business tables -> unchanged after the call."""
        before = self.complaints.copy(), self.businesses.copy()
        cell_counts(self.complaints, self.businesses, 400)
        pd.testing.assert_frame_equal(self.complaints, before[0])
        pd.testing.assert_frame_equal(self.businesses, before[1])


class TestDensityCorrelation(unittest.TestCase):
    """Spearman correlation over the cells."""

    def test_known_example(self):
        """Businesses 0-4, complaints 2, 1, 4, 3, 5 -> rho 0.8, n 5, one cell without a business."""
        businesses = np.array([0, 1, 2, 3, 4])
        cells = pd.DataFrame({"complaint_count": [2, 1, 4, 3, 5], "business_count": businesses,
                              "business_density_per_km2": businesses / cell_area_km2(400)})
        result = density_correlation(cells, 400).iloc[0]
        self.assertAlmostEqual(result["rho"], 0.8)
        self.assertEqual((result["cell_count"], result["complaint_only_cells"], result["business_only_cells"]),
                         (5, 1, 0))
        self.assertEqual((result["complaints"], result["businesses"]), (15, 10))
        self.assertAlmostEqual(result["cell_area_km2"], 0.138564, places=6)

    def test_business_only_cell_counted(self):
        """A cell with a business and no complaint -> business_only_cells 1."""
        cells = pd.DataFrame({"complaint_count": [0, 3, 5], "business_count": [2, 0, 1],
                              "business_density_per_km2": [2.0, 0.0, 1.0]})
        self.assertEqual(density_correlation(cells, 400).iloc[0]["business_only_cells"], 1)


if __name__ == "__main__":
    unittest.main()
