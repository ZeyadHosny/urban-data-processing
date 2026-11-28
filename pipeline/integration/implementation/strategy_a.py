"""
Description:
- Strategy A (geospatial): every business within a radius of each complaint.
"""

import pandas as pd

from pipeline.common import build_tree, pairs_within


# Function to link each complaint to every business within a radius
def match_within(requests, businesses, radius_m, batch_size):
    """
    Description:
    - One row per (complaint, business) pair with haversine distance <= radius_m (one-to-many).
    - Ordered by complaint order, then business order; complaints are queried in batches.

    Input arguments:
        requests (pandas.DataFrame): Cleaned 311 requests with service_request_id, latitude, longitude.
        businesses (pandas.DataFrame): Businesses with business_id, latitude, longitude.
        radius_m (float): Radius in metres, e.g. 200.
        batch_size (int): Complaints per query batch, e.g. 20000.

    Return:
        pandas.DataFrame: columns service_request_id, business_id, distance_m (raises ValueError if a point is
            missing).
    """
    # Stop if a complaint or business has no point
    for table in (requests, businesses):
        if table[["latitude", "longitude"]].isna().any().any():
            raise ValueError("Every complaint and business needs a valid point.")
    # Search tree over the business points
    tree = build_tree(businesses["latitude"], businesses["longitude"])
    # Every business within the radius of each complaint
    query_index, tree_index, distance_m = pairs_within(tree, requests["latitude"], requests["longitude"], radius_m,
                                                       batch_size)
    # Replace row positions by the complaint and business IDs
    return pd.DataFrame({"service_request_id": requests["service_request_id"].array.take(query_index),
                         "business_id": businesses["business_id"].array.take(tree_index),
                         "distance_m": distance_m})
