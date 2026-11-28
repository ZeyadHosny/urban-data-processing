"""
Description:
- Review-text feature per business: the top TF-IDF terms of all its reviews.
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

from pipeline.common import analyze


# Function to check a positive whole-number parameter
def check_positive_integer(value, name):
    """
    Description:
    - The value must be an integer of at least 1 (not a bool).

    Input arguments:
        value (int): Value to check, e.g. 5.
        name (str): Parameter name, used in errors.

    Return:
        None (raises ValueError otherwise).
    """
    # Reject bools, non-integers and values below 1
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")


# Function to pick the top terms of each business
def top_terms(scores, terms, top_k):
    """
    Description:
    - Row by row on the sparse matrix: highest score first, ties by term.

    Input arguments:
        scores (scipy.sparse.csr_matrix): TF-IDF scores, one row per business.
        terms (numpy.ndarray): Term of each column.
        top_k (int): Terms kept per business, e.g. 10.

    Return:
        list[list[str]]: up to top_k terms per row; an empty list for a row without terms.
    """
    keywords = []
    for row in range(scores.shape[0]):
        # Take the terms and scores stored for this business
        start, end = scores.indptr[row], scores.indptr[row + 1]
        row_terms, row_scores = terms[scores.indices[start:end]], scores.data[start:end]
        # Sort by score (high to low), then by term, and keep the first top_k
        order = np.lexsort((row_terms, -row_scores))[:top_k]
        keywords.append(row_terms[order].tolist())
    return keywords


# Function to derive the review keywords of each business
def review_keywords(reviews, min_df, top_k):
    """
    Description:
    - One document per business (all its review texts), preprocessed with analyze.
    - TF-IDF over terms found in at least min_df businesses; the top_k terms by score (ties by term) per business.
    - A business without such a term, or a corpus without any, gets an empty list.

    Input arguments:
        reviews (pandas.DataFrame): Cleaned reviews with business_id and text.
        min_df (int): Minimum number of businesses a term must appear in, e.g. 5.
        top_k (int): Terms kept per business, e.g. 10.

    Return:
        pandas.DataFrame: columns business_id, review_keywords (list of stems), one row per business in order of
            first appearance (raises ValueError if min_df or top_k is not a positive integer).
    """
    check_positive_integer(min_df, "min_df")
    check_positive_integer(top_k, "top_k")
    # One row per business in order of first appearance, with an empty list by default
    business_ids = pd.unique(reviews["business_id"])
    empty = pd.DataFrame({"business_id": business_ids, "review_keywords": [[] for _ in business_ids]})
    # No token in any review means no term to score
    if not any(analyze(text) for text in reviews["text"]):
        return empty

    # Join the reviews of each business into one document, one business at a time
    documents = (" ".join(texts) for _, texts in reviews.groupby("business_id", sort=False)["text"])
    # Count the stemmed terms of each document
    counter = CountVectorizer(analyzer=analyze)
    counts = counter.fit_transform(documents)
    # Identify terms found in at least min_df businesses
    frequent = np.bincount(counts.indices, minlength=counts.shape[1]) >= min_df
    if not frequent.any():
        return empty
    # Weight the kept terms by TF-IDF
    scores = TfidfTransformer().fit_transform(counts[:, frequent]).tocsr()
    terms = counter.get_feature_names_out()[frequent]
    # Store the top terms of each business
    return empty.assign(review_keywords=top_terms(scores, terms, top_k))
