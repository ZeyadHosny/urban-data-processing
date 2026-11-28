"""
Description:
- Date coverage of the cleaned business, review and 311 tables.
"""

import pandas as pd


# Function to find the first and last date of a datetime column
def date_range(values, column):
    """
    Description:
    - Earliest and latest calendar date as ISO text, as stored (no time-zone conversion).

    Input arguments:
        values (pandas.Series): Datetime values.
        column (str): Column name, used in errors.

    Return:
        tuple: (first_date, last_date), both missing for an empty column (raises ValueError if the column is not
            datetime or a value is missing).
    """
    # Stop if the column is not datetime or has a missing value
    if not pd.api.types.is_datetime64_any_dtype(values.dtype) or values.isna().any():
        raise ValueError(f"{column}: missing or unparseable dates.")
    # No dates for an empty column
    if values.empty:
        return pd.NA, pd.NA
    # First and last calendar date, as stored
    return values.min().date().isoformat(), values.max().date().isoformat()


# Function to summarize the date coverage of the cleaned tables
def time_coverage(business, reviews, requests):
    """
    Description:
    - One row per table: records, first and last date, and closed businesses.
    - Review dates are local Yelp times without a zone; 311 dates are UTC dates.

    Input arguments:
        business (pandas.DataFrame): Cleaned businesses with is_open.
        reviews (pandas.DataFrame): Cleaned reviews with review_datetime (datetime).
        requests (pandas.DataFrame): Cleaned 311 requests with requested_datetime (UTC datetime).

    Return:
        pandas.DataFrame: columns dataset, records, first_date, last_date, closed_businesses (dates missing for
            businesses; closed_businesses missing for reviews and requests) (raises ValueError naming the column
            if a date is missing).
    """
    # Date ranges of the reviews and requests
    review_first, review_last = date_range(reviews["review_datetime"], "review_datetime")
    request_first, request_last = date_range(requests["requested_datetime"], "requested_datetime")
    # One row per table
    rows = [
        {"dataset": "Yelp businesses", "records": len(business), "first_date": pd.NA, "last_date": pd.NA,
         "closed_businesses": int((business["is_open"] == 0).sum())},
        {"dataset": "Yelp reviews", "records": len(reviews), "first_date": review_first, "last_date": review_last,
         "closed_businesses": pd.NA},
        {"dataset": "311 requests", "records": len(requests), "first_date": request_first, "last_date": request_last,
         "closed_businesses": pd.NA},
    ]
    return pd.DataFrame(rows)
