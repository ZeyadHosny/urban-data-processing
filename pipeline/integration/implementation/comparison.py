"""
Description:
- Integrated complaint table and the comparison of the three strategies.
"""

import pandas as pd


# Function to count the matches of each key
def match_counts(keys, matched_keys):
    """
    Description:
    - Number of times each key occurs among the matched keys; 0 if it never occurs.

    Input arguments:
        keys (pandas.Series): One key per complaint, e.g. its service_request_id.
        matched_keys (pandas.Series): Keys of the matches, e.g. the service_request_id of each link.

    Return:
        pandas.Series: int64 counts aligned with keys.
    """
    return keys.map(matched_keys.value_counts()).fillna(0).astype("int64")


# Function to add the match flags and counts of each strategy to every complaint
def integrate_complaints(requests, a_links, b_mapping, c_links):
    """
    Description:
    - Every cleaned complaint once, in order, with the number of Strategy A businesses, Strategy B category labels
      (through its complaint type) and Strategy C candidates; each flag is count > 0.

    Input arguments:
        requests (pandas.DataFrame): Cleaned 311 requests.
        a_links (pandas.DataFrame): Strategy A links.
        b_mapping (pandas.DataFrame): Strategy B mapping (service_type, category_label, cosine).
        c_links (pandas.DataFrame): Strategy C links.

    Return:
        pandas.DataFrame: requests plus is_matched_a, a_business_count, is_matched_b, b_label_count, is_matched_c,
            c_candidate_count.
    """
    # Matches per complaint; Strategy B matches come through the complaint type
    a_count = match_counts(requests["service_request_id"], a_links["service_request_id"])
    b_count = match_counts(requests["service_type"], b_mapping["service_type"])
    c_count = match_counts(requests["service_request_id"], c_links["service_request_id"])
    return requests.assign(is_matched_a=a_count > 0, a_business_count=a_count, is_matched_b=b_count > 0,
                           b_label_count=b_count, is_matched_c=c_count > 0, c_candidate_count=c_count)


# Function to compare the matched complaints of the three strategies
def compare_strategies(integrated, a_links, b_mapping, c_links, radius_m):
    """
    Description:
    - One row per strategy: method, unit of a match, matched complaints (count and percent of all complaints,
      rounded to 1 decimal) and output rows.

    Input arguments:
        integrated (pandas.DataFrame): Result of integrate_complaints.
        a_links (pandas.DataFrame): Strategy A links.
        b_mapping (pandas.DataFrame): Strategy B mapping.
        c_links (pandas.DataFrame): Strategy C links.
        radius_m (float): Strategy A radius in metres, e.g. 200.

    Return:
        pandas.DataFrame: columns strategy, method, match_unit, matched_complaint_count, matched_percent,
            output_row_count.
    """
    strategies = [
        ("A", f"geospatial: every business within {radius_m:g} m (haversine)", "businesses", "is_matched_a",
         a_links),
        ("B", "feature-based: TF-IDF cosine of complaint type and category labels, best positive labels kept",
         "category labels", "is_matched_b", b_mapping),
        ("C", f"hybrid: businesses within {radius_m:g} m with positive category similarity, ranked",
         "ranked businesses", "is_matched_c", c_links),
    ]
    rows = []
    for strategy, method, unit, flag, output in strategies:
        # Matched complaints are counted once, whatever their number of matches
        matched = int(integrated[flag].sum())
        rows.append({"strategy": strategy, "method": method, "match_unit": unit, "matched_complaint_count": matched,
                     "matched_percent": round(100 * matched / len(integrated), 1) if len(integrated) else 0.0,
                     "output_row_count": len(output)})
    return pd.DataFrame(rows)
