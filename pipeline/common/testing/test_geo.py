"""Unit tests for common.geo."""
import math
import unittest

import numpy as np

from pipeline.common import EARTH_RADIUS_M, build_tree, haversine_m, nearest_distance_m, pairs_within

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


if __name__ == "__main__":
    unittest.main()
