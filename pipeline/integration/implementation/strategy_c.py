"""
Description:
- Strategy C (hybrid): Strategy A candidates scored by category similarity and ranked within each complaint.
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


# Function to rank the nearby businesses of each complaint by category similarity
def rank_candidates(links, requests, businesses, vectorizer):
    """
    Description:
    - Score every Strategy A pair by the cosine of the complaint type and the business categories, with the
      Strategy B vectorizer; one type-by-business similarity matrix is computed once.
    - Keep the pairs with a positive score, in Strategy A order; candidate_rank = 1, 2, ... within each complaint by
      score (high to low), then distance, then business_id.

    Input arguments:
        links (pandas.DataFrame): Strategy A links with service_request_id, business_id, distance_m.
        requests (pandas.DataFrame): Cleaned 311 requests with service_request_id, service_type.
        businesses (pandas.DataFrame): Businesses with business_id, categories.
        vectorizer (TfidfVectorizer): The fitted Strategy B vectorizer.

    Return:
        pandas.DataFrame: columns service_request_id, business_id, cosine, distance_m, candidate_rank (raises
            ValueError if a link refers to an unknown complaint or business).
    """
    types = list(pd.unique(requests["service_type"]))
    # Similarity of every complaint type to every business, computed once; only nearby pairs are used below
    similarity = cosine_similarity(vectorizer.transform(types), vectorizer.transform(businesses["categories"]))
    # Row of each link's complaint and business in the tables
    request_position = pd.Index(requests["service_request_id"]).get_indexer(links["service_request_id"])
    business_position = pd.Index(businesses["business_id"]).get_indexer(links["business_id"])
    if (request_position < 0).any() or (business_position < 0).any():
        raise ValueError("Links refer to unknown complaints or businesses.")
    # Look up the score of each pair and keep the positive ones
    type_code = pd.Index(types).get_indexer(requests["service_type"])
    cosine = similarity[type_code[request_position], business_position]
    positive = cosine > 0
    kept = links.loc[positive].reset_index(drop=True)
    candidates = pd.DataFrame({"service_request_id": kept["service_request_id"], "business_id": kept["business_id"],
                               "cosine": cosine[positive], "distance_m": kept["distance_m"]})

    # Rank within each complaint: score (high to low), then distance, then business_id
    group = request_position[positive]
    order = np.lexsort((candidates["business_id"].to_numpy(dtype=object), candidates["distance_m"].to_numpy(),
                        -candidates["cosine"].to_numpy(), group))
    # Start of each complaint's block in the sorted order
    sorted_group = group[order]
    starts = np.ones(len(order), dtype=bool)
    starts[1:] = sorted_group[1:] != sorted_group[:-1]
    first = np.maximum.accumulate(np.where(starts, np.arange(len(order)), 0))
    # Position within the block, written back to the rows in Strategy A order
    ranks = np.empty(len(order), dtype=np.int64)
    ranks[order] = np.arange(len(order)) - first + 1
    return candidates.assign(candidate_rank=ranks)
