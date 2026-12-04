"""
Description:
- Haversine distances between latitude/longitude points with a scikit-learn BallTree.
- Local metre coordinates and the layout of a regular hexagonal grid over points.
"""

import math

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


# Function to convert latitude and longitude to local metre coordinates
def to_local_m(lat, lon, grid):
    """
    Description:
    - x = R cos(lat0) dlon, y = R dlat (radians), measured from the grid origin.

    Input arguments:
        lat (array-like): Latitudes in degrees, e.g. [39.95, 39.96].
        lon (array-like): Longitudes in degrees, same length.
        grid (dict): Grid from hex_grid (uses lat_min, lon_min and lat0).

    Return:
        tuple: (x, y) numpy arrays in metres east and north of the origin.
    """
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    x = EARTH_RADIUS_M * math.cos(math.radians(grid["lat0"])) * np.radians(lon - grid["lon_min"])
    y = EARTH_RADIUS_M * np.radians(lat - grid["lat_min"])
    return x, y


# Function to lay out a grid of regular hexagons over points
def hex_grid(lat, lon, width_m):
    """
    Description:
    - Origin at the minimum latitude and longitude of the points; x scaled at lat0, the midpoint of their latitude
      range.
    - Hexagons width_m wide (flat side to flat side), rows width_m * sqrt(3) apart in Matplotlib's hexbin layout;
      the extent starts at the minimum coordinates and ends in whole cells past the maximum ones.
    - Cells have equal areas in the local plane; their ground areas are approximate.

    Input arguments:
        lat (array-like): Latitudes in degrees, e.g. [39.95, 39.96].
        lon (array-like): Longitudes in degrees, same length.
        width_m (float): Hexagon width in metres, e.g. 400.

    Return:
        dict: lat_min, lon_min, lat0, width_m, columns, rows and extent_m (x min, x max, y min, y max in metres)
            (raises ValueError if width_m is not positive, the lengths differ, or there is no point or a
            non-finite coordinate).
    """
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    # Check the width and the points
    if not (math.isfinite(width_m) and width_m > 0):
        raise ValueError(f"width_m must be a positive finite number, got {width_m}.")
    if lat.shape != lon.shape:
        raise ValueError(f"lat and lon differ in length: {lat.shape} vs {lon.shape}.")
    if lat.size == 0 or not (np.isfinite(lat).all() and np.isfinite(lon).all()):
        raise ValueError("The grid needs at least one point and finite coordinates.")

    # Origin and reference latitude
    grid = {"lat_min": lat.min(), "lon_min": lon.min(), "lat0": (lat.min() + lat.max()) / 2, "width_m": width_m}
    x, y = to_local_m(lat, lon, grid)
    # Whole cells reaching past the largest coordinates
    row_step = width_m * math.sqrt(3)
    columns, rows = int(x.max() // width_m) + 1, int(y.max() // row_step) + 1
    grid.update(columns=columns, rows=rows, extent_m=(0.0, columns * width_m, 0.0, rows * row_step))
    return grid
