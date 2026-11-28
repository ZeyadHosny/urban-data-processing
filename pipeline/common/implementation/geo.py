"""
Description:
- Haversine distances between latitude/longitude points with a scikit-learn BallTree.
"""

import numpy as np
from sklearn.neighbors import BallTree

EARTH_RADIUS_M = 6_371_000


# Function to convert latitude and longitude to radians
def to_radians(lat, lon):
    """
    Description:
    - Stack latitude and longitude in degrees as an (n, 2) array in radians.

    Input arguments:
        lat (array-like): Latitudes in degrees, e.g. [39.95, 39.96].
        lon (array-like): Longitudes in degrees, same length, e.g. [-75.16, -75.17].

    Return:
        numpy.ndarray: (n, 2) array of [latitude, longitude] in radians (raises ValueError if the lengths differ).
    """
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    # Reject coordinate arrays of different shapes
    if lat.shape != lon.shape:
        raise ValueError(f"lat and lon differ in length: {lat.shape} vs {lon.shape}.")
    # Stack as [latitude, longitude] in radians
    return np.radians(np.column_stack([lat, lon]))


# Function to measure the distance between paired points
def haversine_m(lat1, lon1, lat2, lon2):
    """
    Description:
    - Haversine distance between point i of the first set and point i of the second set.

    Input arguments:
        lat1 (array-like): Latitudes of the first points in degrees.
        lon1 (array-like): Longitudes of the first points in degrees.
        lat2 (array-like): Latitudes of the second points in degrees, same length.
        lon2 (array-like): Longitudes of the second points in degrees, same length.

    Return:
        numpy.ndarray: distance in metres per pair (raises ValueError if the lengths differ).
    """
    first, second = to_radians(lat1, lon1), to_radians(lat2, lon2)
    # Stop if the two point sets differ in length
    if first.shape != second.shape:
        raise ValueError(f"Point sets differ in length: {first.shape} vs {second.shape}.")
    # Haversine formula on the sphere of radius EARTH_RADIUS_M
    half = np.sin((second - first) / 2) ** 2
    angle = half[:, 0] + np.cos(first[:, 0]) * np.cos(second[:, 0]) * half[:, 1]
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(angle))


# Function to build a search tree over points
def build_tree(lat, lon):
    """
    Description:
    - Build a BallTree with the haversine metric; tree row i is point i.

    Input arguments:
        lat (array-like): Latitudes in degrees, without missing values.
        lon (array-like): Longitudes in degrees, same length.

    Return:
        sklearn.neighbors.BallTree: tree over the points.
    """
    return BallTree(to_radians(lat, lon), metric="haversine")


# Function to measure the distance to the nearest tree point
def nearest_distance_m(tree, lat, lon):
    """
    Description:
    - Haversine distance from each query point to its nearest tree point.

    Input arguments:
        tree (sklearn.neighbors.BallTree): Tree from build_tree.
        lat (array-like): Query latitudes in degrees, without missing values.
        lon (array-like): Query longitudes in degrees, same length.

    Return:
        numpy.ndarray: distance in metres per query point, in query order.
    """
    points = to_radians(lat, lon)
    # No query points, no distances
    if len(points) == 0:
        return np.empty(0)
    # Nearest tree point of each query point
    distance, _ = tree.query(points, k=1)
    # Convert radians to metres
    return distance[:, 0] * EARTH_RADIUS_M


# Function to find every tree point within a radius of each query point
def pairs_within(tree, lat, lon, radius_m, batch_size):
    """
    Description:
    - Every (query point, tree point) pair with haversine distance <= radius_m, queried in batches.
    - Pairs are ordered by query row, then tree row.

    Input arguments:
        tree (sklearn.neighbors.BallTree): Tree from build_tree.
        lat (array-like): Query latitudes in degrees, without missing values.
        lon (array-like): Query longitudes in degrees, same length.
        radius_m (float): Radius in metres, e.g. 200.
        batch_size (int): Query points per batch, e.g. 20000.

    Return:
        tuple: (query_index, tree_index, distance_m) numpy arrays of equal length
            (raises ValueError if radius_m is not positive or batch_size is below 1).
    """
    # Check the radius and the batch size
    if not radius_m > 0:
        raise ValueError(f"radius_m must be positive, got {radius_m}.")
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}.")

    points = to_radians(lat, lon)
    query_parts, tree_parts, distance_parts = [], [], []
    # Query the points in batches
    for start in range(0, len(points), batch_size):
        # Every tree point within the radius, given in radians
        indices, distances = tree.query_radius(points[start:start + batch_size], r=radius_m / EARTH_RADIUS_M,
                                               return_distance=True)
        # Flatten the matches into one row per pair, distances in metres
        counts = [len(tree_rows) for tree_rows in indices]
        query_index = np.repeat(np.arange(start, start + len(indices), dtype=np.int64), counts)
        tree_index = np.concatenate(indices).astype(np.int64)
        distance_m = np.concatenate(distances) * EARTH_RADIUS_M
        # Order the pairs by query row, then tree row
        order = np.lexsort((tree_index, query_index))
        query_parts.append(query_index[order])
        tree_parts.append(tree_index[order])
        distance_parts.append(distance_m[order])

    # No query points, no pairs
    if not query_parts:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0)
    # Join the batches
    return np.concatenate(query_parts), np.concatenate(tree_parts), np.concatenate(distance_parts)
