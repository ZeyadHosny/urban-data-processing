"""Unit tests for common.geo."""
import math
import unittest

import numpy as np

from pipeline.common import (EARTH_RADIUS_M, build_tree, haversine_m, hex_grid, nearest_distance_m, pairs_within,
                             to_local_m)

METRES_PER_DEGREE = EARTH_RADIUS_M * math.pi / 180
TREE_LAT = [40.0, 39.95, 39.95005, 39.9501]
TREE_LON = [-75.0, -75.16, -75.16, -75.16]


class TestNearestDistance(unittest.TestCase):
    """Distance from query points to the nearest tree point."""

    def test_one_degree_of_latitude(self):
        """Points 1 degree apart on a meridian -> R * pi / 180 metres."""
        tree = build_tree([0.0], [0.0])
        self.assertAlmostEqual(nearest_distance_m(tree, [1.0], [0.0])[0], METRES_PER_DEGREE, places=6)

    def test_nearest_point_chosen(self):
        """Query next to the second tree point -> its distance, not the first point's."""
        tree = build_tree([0.0, 1.0], [0.0, 0.0])
        self.assertAlmostEqual(nearest_distance_m(tree, [0.9], [0.0])[0], 0.1 * METRES_PER_DEGREE, places=4)

    def test_empty_query(self):
        """No query points -> empty array."""
        self.assertEqual(len(nearest_distance_m(build_tree([0.0], [0.0]), [], [])), 0)

    def test_lengths_must_match(self):
        """Two latitudes, one longitude -> ValueError."""
        with self.assertRaises(ValueError):
            build_tree([0.0, 1.0], [0.0])


class TestHaversine(unittest.TestCase):
    """Distance between paired points."""

    def test_paired_distances(self):
        """1 degree on a meridian and the same point -> R * pi / 180 metres and 0 metres."""
        distance = haversine_m([0.0, 39.95], [0.0, -75.16], [1.0, 39.95], [0.0, -75.16])
        self.assertAlmostEqual(distance[0], METRES_PER_DEGREE, places=6)
        self.assertEqual(distance[1], 0.0)

    def test_lengths_must_match(self):
        """Two first points, one second point -> ValueError."""
        with self.assertRaises(ValueError):
            haversine_m([0.0, 1.0], [0.0, 0.0], [0.0], [0.0])


class TestPairsWithin(unittest.TestCase):
    """Pairs of query and tree points within a radius."""

    def test_pairs_within_radius_in_row_order(self):
        """Radius 20 m -> the three close tree points (11.1, 5.6 and 0 m away), in tree-row order."""
        tree = build_tree(TREE_LAT, TREE_LON)
        query_index, tree_index, distance_m = pairs_within(tree, [39.9501], [-75.16], 20, 10)
        self.assertEqual(query_index.tolist(), [0, 0, 0])
        self.assertEqual(tree_index.tolist(), [1, 2, 3])
        np.testing.assert_allclose(distance_m, [0.0001, 0.00005, 0.0] * np.array(METRES_PER_DEGREE), atol=1e-6)

    def test_pairs_ordered_by_query_then_tree_row(self):
        """Two query points -> all pairs of query 0 first, each query's tree rows ascending."""
        tree = build_tree(TREE_LAT, TREE_LON)
        query_index, tree_index, _ = pairs_within(tree, [39.95, 40.0], [-75.16, -75.0], 20, 10)
        self.assertEqual(list(zip(query_index.tolist(), tree_index.tolist())), [(0, 1), (0, 2), (0, 3), (1, 0)])

    def test_batch_size_does_not_change_result(self):
        """Batch sizes 1 and 100 -> identical pairs and distances."""
        tree = build_tree(TREE_LAT, TREE_LON)
        lat, lon = [39.95, 40.0, 39.9501], [-75.16, -75.0, -75.16]
        small = pairs_within(tree, lat, lon, 20, 1)
        large = pairs_within(tree, lat, lon, 20, 100)
        for small_part, large_part in zip(small, large):
            np.testing.assert_array_equal(small_part, large_part)

    def test_no_pairs_and_empty_query(self):
        """Point far from every tree point, or no query points -> empty arrays."""
        tree = build_tree(TREE_LAT, TREE_LON)
        for lat, lon in [([0.0], [0.0]), ([], [])]:
            self.assertEqual([len(part) for part in pairs_within(tree, lat, lon, 20, 10)], [0, 0, 0])

    def test_invalid_radius_or_batch_rejected(self):
        """Radius 0 or batch size 0 -> ValueError."""
        tree = build_tree(TREE_LAT, TREE_LON)
        for radius_m, batch_size in [(0, 10), (20, 0)]:
            with self.assertRaises(ValueError):
                pairs_within(tree, [39.95], [-75.16], radius_m, batch_size)

    def test_inputs_unchanged(self):
        """Query lists -> unchanged after the call."""
        tree = build_tree(TREE_LAT, TREE_LON)
        lat, lon = [39.95, 40.0], [-75.16, -75.0]
        pairs_within(tree, lat, lon, 20, 10)
        self.assertEqual((lat, lon), ([39.95, 40.0], [-75.16, -75.0]))


class TestHexGrid(unittest.TestCase):
    """Local metre coordinates and the hexagonal grid layout."""

    def test_origin_and_point_north(self):
        """South-west point and a point 0.01 degree north -> (0, 0) and y = 0.01 * R * pi / 180, x = 0."""
        grid = hex_grid([39.95, 39.96], [-75.16, -75.16], 400)
        x, y = to_local_m([39.95, 39.96], [-75.16, -75.16], grid)
        np.testing.assert_allclose(x, [0.0, 0.0], atol=1e-9)
        np.testing.assert_allclose(y, [0.0, 0.01 * METRES_PER_DEGREE])
        self.assertAlmostEqual(grid["lat0"], 39.955)

    def test_exact_multiple_gets_an_extra_column(self):
        """Largest x exactly 2 widths (width = x / 2) -> 3 columns and 1 row; extent 3 widths by width * sqrt(3)."""
        lat, lon = [39.95, 39.95], [-75.16, -75.15]
        x_max = to_local_m(lat, lon, hex_grid(lat, lon, 400))[0].max()
        grid = hex_grid(lat, lon, x_max / 2)
        self.assertEqual((grid["columns"], grid["rows"]), (3, 1))
        self.assertEqual(grid["extent_m"][1], 3 * (x_max / 2))
        self.assertAlmostEqual(grid["extent_m"][3], x_max / 2 * math.sqrt(3))

    def test_invalid_input_rejected(self):
        """No point, a missing coordinate, unequal lengths or width 0 -> ValueError."""
        for lat, lon, width_m in [([], [], 400), ([39.95, np.nan], [-75.16, -75.15], 400),
                                  ([39.95, 39.96], [-75.16], 400), ([39.95], [-75.16], 0)]:
            with self.assertRaises(ValueError):
                hex_grid(lat, lon, width_m)


if __name__ == "__main__":
    unittest.main()
