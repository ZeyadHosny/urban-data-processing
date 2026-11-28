"""
Description:
- Study-area filter for Yelp businesses and selection of their reviews from the review file.
"""

import re

import pandas as pd


# Function to keep the businesses of the study area
def filter_philadelphia(business, state="PA", zip_prefix="191"):
    """
    Description:
    - Keep rows whose state equals state and whose original ZIP, stripped, is exactly 5 digits starting with
      zip_prefix (an operational approximation of the city, not a boundary test).

    Input arguments:
        business (pandas.DataFrame): Businesses with standardized names, ZIP as read (column zip_code).
        state (str): State code, e.g. "PA".
        zip_prefix (str): ZIP prefix, e.g. "191".

    Return:
        pandas.DataFrame: the selected rows in their original order.
    """
    # Five digits starting with the prefix
    pattern = re.compile(rf"{re.escape(zip_prefix)}\d{{{5 - len(zip_prefix)}}}")
    # Strip the ZIP codes as read; missing becomes empty
    zips = business["zip_code"].map(lambda value: value.strip() if isinstance(value, str) else "")
    in_zip = zips.map(lambda value: pattern.fullmatch(value) is not None)
    # Keep the rows with the state and a matching ZIP
    return business[(business["state"] == state) & in_zip]


# Function to read the reviews of given businesses
def read_reviews_for(path, business_ids, chunk_size):
    """
    Description:
    - Read the review file in chunks, scanning every record, and keep the reviews of the given businesses.
    - Values are kept as read (no type or date conversion).

    Input arguments:
        path (str or Path): Yelp review JSON-lines file.
        business_ids (set[str]): Businesses whose reviews are kept.
        chunk_size (int): Records per chunk, e.g. 100000.

    Return:
        tuple: (reviews as a pandas.DataFrame with the file's columns, records read as int); an empty match keeps
            the columns.
    """
    kept = []
    records_read = 0
    columns = None
    # Read the JSON records in chunks, values as stored
    with pd.read_json(path, lines=True, chunksize=chunk_size, dtype=False) as reader:
        for chunk in reader:
            # Count every record read
            records_read += len(chunk)
            columns = columns if columns is not None else list(chunk.columns)
            # Keep the reviews of the given businesses
            kept.append(chunk[chunk["business_id"].isin(business_ids)])
    # Join the kept rows; an empty match keeps the file's columns
    reviews = pd.concat(kept, ignore_index=True) if kept else pd.DataFrame(columns=columns or [])
    return reviews, records_read
