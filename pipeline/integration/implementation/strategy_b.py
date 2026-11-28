"""
Description:
- Strategy B (feature-based): complaint types matched to business category labels by TF-IDF cosine similarity.
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from pipeline.common import analyze


# Function to fit the TF-IDF vectorizer on the labels
def fit_label_vectorizer(types, labels):
    """
    Description:
    - Fit TF-IDF once on the distinct texts of the complaint types and category labels, preprocessed with analyze.

    Input arguments:
        types (list[str]): Complaint types, e.g. ["pothole repair"].
        labels (list[str]): Category labels, e.g. ["auto repair"].

    Return:
        sklearn.feature_extraction.text.TfidfVectorizer: the fitted vectorizer, also used by Strategy C.
    """
    # Each distinct text is one document
    documents = list(dict.fromkeys([*types, *labels]))
    return TfidfVectorizer(analyzer=analyze).fit(documents)


# Function to match each complaint type to its most similar category labels
def match_types(vectorizer, types, labels, tol):
    """
    Description:
    - Cosine similarity of every type and label vector; each type keeps every label with a positive score within
      tol of its best score (ties kept). A type without a positive score has no match.

    Input arguments:
        vectorizer (TfidfVectorizer): Result of fit_label_vectorizer.
        types (list[str]): Complaint types.
        labels (list[str]): Category labels.
        tol (float): Tie tolerance, e.g. 1e-12.

    Return:
        pandas.DataFrame: columns service_type, category_label, cosine; ordered by type, then label order.
    """
    # Similarity of every complaint type to every category label
    scores = cosine_similarity(vectorizer.transform(types), vectorizer.transform(labels))
    rows = []
    for position, service_type in enumerate(types):
        row = scores[position]
        best = row.max() if row.size else 0.0
        # Keep the positive labels tied with the best score
        for label_position in np.flatnonzero((row > 0) & (row >= best - tol)):
            rows.append({"service_type": service_type, "category_label": labels[label_position],
                         "cosine": float(row[label_position])})
    return pd.DataFrame(rows, columns=["service_type", "category_label", "cosine"])
