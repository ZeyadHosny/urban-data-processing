"""
Description:
- Study universe (ZIP codes present in both cleaned tables) and complaint and business counts per ZIP code.
"""

import pandas as pd


# Function to find the ZIP codes present in both tables
def shared_zips(complaints, businesses):
    """
    Description:
    - The study universe: ZIP codes found in both the complaints and the businesses.

    Input arguments:
        complaints (pandas.DataFrame): Cleaned complaints with zip_code.
        businesses (pandas.DataFrame): Businesses with zip_code.

    Return:
        list[str]: shared ZIP codes, sorted.
    """
    return sorted(set(complaints["zip_code"].dropna()) & set(businesses["zip_code"].dropna()))


# Function to count complaints and businesses per ZIP code
def zip_counts(complaints, businesses):
    """
    Description:
    - One row per ZIP code found in either table; a count is missing (never zero) where the ZIP code is absent from
      that table, and is_in_both_datasets marks the shared ZIP codes.
    - Shared ZIP codes first, by complaint count (high to low), then by ZIP code; then the one-sided ZIP codes by
      ZIP code.

    Input arguments:
        complaints (pandas.DataFrame): Cleaned complaints with zip_code.
        businesses (pandas.DataFrame): Businesses with zip_code.

    Return:
        pandas.DataFrame: columns zip_code, complaint_count, business_count, is_in_both_datasets.
    """
    # Complaints and businesses per ZIP code
    complaint_counts = complaints["zip_code"].value_counts()
    business_counts = businesses["zip_code"].value_counts()
    # Every ZIP code of either table; an absent side stays missing
    table = pd.DataFrame({"zip_code": sorted(set(complaint_counts.index) | set(business_counts.index))})
    table["complaint_count"] = table["zip_code"].map(complaint_counts).astype("Int64")
    table["business_count"] = table["zip_code"].map(business_counts).astype("Int64")
    table["is_in_both_datasets"] = table["complaint_count"].notna() & table["business_count"].notna()
    # Shared ZIP codes by complaint count, then the one-sided ZIP codes by ZIP code
    shared = table[table["is_in_both_datasets"]].sort_values(["complaint_count", "zip_code"], ascending=[False, True],
                                                             kind="stable")
    return pd.concat([shared, table[~table["is_in_both_datasets"]]], ignore_index=True)
