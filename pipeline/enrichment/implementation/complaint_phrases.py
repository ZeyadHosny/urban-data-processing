"""
Description:
- Complaint-type labels used as description proxies: whole-label n-grams (key phrases) counted by requests.
"""

import pandas as pd

from pipeline.common import blank_values


# Function to count each complaint label as one n-gram
def summarize_complaints(requests, column="service_type"):
    """
    Description:
    - Each distinct normalized label is one n-gram; n is its number of words, split on whitespace.
    - Ordered by requests (high to low), then by n-gram.

    Input arguments:
        requests (pandas.DataFrame): Cleaned 311 requests.
        column (str): Label column, e.g. "service_type".

    Return:
        pandas.DataFrame: columns ngram, n_words, requests, share (requests / all input rows) (raises ValueError
            if a label is missing or blank).
    """
    labels = requests[column]
    # Stop if any label is missing or blank
    if blank_values(labels).any():
        raise ValueError(f"{column}: missing or blank labels; run the missing-values step first.")
    # Count the requests of each label
    counts = labels.value_counts()
    phrases = pd.DataFrame({"ngram": counts.index.astype(str), "requests": counts.to_numpy()})
    # Order by requests (high to low), then by n-gram
    phrases = phrases.sort_values(["requests", "ngram"], ascending=[False, True], kind="stable", ignore_index=True)
    # Add the word count and the share of all requests
    return pd.DataFrame({"ngram": phrases["ngram"], "n_words": phrases["ngram"].str.split().str.len(),
                         "requests": phrases["requests"], "share": phrases["requests"] / len(labels)})
