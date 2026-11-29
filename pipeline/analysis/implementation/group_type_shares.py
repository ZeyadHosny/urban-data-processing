"""
Description:
- Complaint-type shares near the businesses of each category group (Strategy A links) and the heatmap type list.
"""

import pandas as pd

HEATMAP_FIELD = "complaint_type"


# Function to read and check the heatmap complaint types
def load_heatmap_types(path, valid_types=None):
    """
    Description:
    - Read the fixed list of complaint types shown in the heatmap; file order has no effect on the plot.

    Input arguments:
        path (str or Path): CSV with one column complaint_type.
        valid_types (pandas.Series or None): Cleaned complaint types each entry must match; None skips this check.

    Return:
        list[str]: the complaint types (raises ValueError for another header, no entry, a blank or repeated
            entry, or an entry that is not a cleaned complaint type).
    """
    # Read every entry as text, blank lines included
    table = pd.read_csv(path, dtype=str, keep_default_na=False, skip_blank_lines=False)
    # Header, at least one entry, no blank or repeated entry
    if list(table.columns) != [HEATMAP_FIELD]:
        raise ValueError(f"{path}: the only column must be {HEATMAP_FIELD}.")
    types = table[HEATMAP_FIELD].tolist()
    if not types or any(not value.strip() for value in types) or len(set(types)) != len(types):
        raise ValueError(f"{path}: entries must be present, nonblank and unique.")
    # Every entry must be a cleaned complaint type
    unknown = [] if valid_types is None else sorted(set(types) - set(valid_types))
    if unknown:
        raise ValueError(f"{path}: not cleaned complaint types: {unknown}.")
    return types


# Function to keep the Strategy A links between the given complaints and businesses
def links_between(a_links, complaints, businesses):
    """
    Description:
    - Links whose complaint and business are both in the given tables (the two ends need not share a ZIP code).

    Input arguments:
        a_links (pandas.DataFrame): Strategy A links.
        complaints (pandas.DataFrame): Complaints, e.g. all cleaned complaints.
        businesses (pandas.DataFrame): Businesses, e.g. all enriched businesses.

    Return:
        pandas.DataFrame: the kept links, in their original order.
    """
    # Keep links whose complaint and business are both in the given tables
    return a_links[a_links["service_request_id"].isin(complaints["service_request_id"])
                   & a_links["business_id"].isin(businesses["business_id"])]


# Function to compute the complaint-type shares near each category group
def group_type_shares(complaints, businesses, a_links):
    """
    Description:
    - Per category group: its businesses, the distinct complaints linked to any of them, and for
      each complaint type the distinct complaints of that type and their share of the group's complaints.
    - A complaint near businesses of several groups counts in each of them; every observed type is kept.

    Input arguments:
        complaints (pandas.DataFrame): Cleaned complaints with service_request_id, service_type.
        businesses (pandas.DataFrame): Enriched businesses with business_id, category_groups (lists).
        a_links (pandas.DataFrame): Strategy A links.

    Return:
        pandas.DataFrame: columns category_group, group_business_count, group_complaint_count, service_type,
            complaint_count, share; ordered by group, then complaint count (high to low), then type.
    """
    links = links_between(a_links, complaints, businesses)
    # One row per business and group
    groups = businesses[["business_id", "category_groups"]].explode("category_groups").rename(
        columns={"category_groups": "category_group"})
    group_businesses = groups.groupby("category_group")["business_id"].nunique()
    # Distinct complaints near each group, with their type
    near = links[["service_request_id", "business_id"]].merge(groups, on="business_id")
    near = near[["category_group", "service_request_id"]].drop_duplicates()
    near = near.merge(complaints[["service_request_id", "service_type"]], on="service_request_id")
    group_complaints = near.groupby("category_group").size()
    # Distinct complaints of each type per group, as a share of the group's complaints
    shares = near.groupby(["category_group", "service_type"]).size().rename("complaint_count").reset_index()
    shares["group_business_count"] = shares["category_group"].map(group_businesses).astype("int64")
    shares["group_complaint_count"] = shares["category_group"].map(group_complaints).astype("int64")
    shares["share"] = shares["complaint_count"] / shares["group_complaint_count"]
    columns = ["category_group", "group_business_count", "group_complaint_count", "service_type", "complaint_count",
               "share"]
    return shares[columns].sort_values(["category_group", "complaint_count", "service_type"],
                                       ascending=[True, False, True], kind="stable", ignore_index=True)


# Function to order the heatmap types by their Strategy A matches
def heatmap_row_order(complaints, businesses, a_links, heatmap_types):
    """
    Description:
    - Order the heatmap types by their distinct complaints with at least one Strategy A link to the given businesses
      (high to low), ties alphabetical.

    Input arguments:
        complaints (pandas.DataFrame): Cleaned complaints.
        businesses (pandas.DataFrame): Enriched businesses.
        a_links (pandas.DataFrame): Strategy A links.
        heatmap_types (list[str]): Result of load_heatmap_types.

    Return:
        list[tuple]: (complaint type, matched complaints) in plot order.
    """
    # Complaints with at least one link, counted by type
    linked = links_between(a_links, complaints, businesses)["service_request_id"]
    counts = complaints.loc[complaints["service_request_id"].isin(linked), "service_type"].value_counts()
    return sorted(((value, int(counts.get(value, 0))) for value in heatmap_types),
                  key=lambda item: (-item[1], item[0]))
