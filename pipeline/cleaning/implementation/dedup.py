"""
Description:
- Duplicate removal: exact 311 copies (R1), same 311 issue, place and local day (R2), duplicate Yelp listings
  (R3), exact review copies (R4), and relinking of reviews to the kept listings.
"""

from pipeline.common import blank_values, build_tree, pairs_within, parse_integers

INFORMATION_REQUEST = "information request"


# Function to drop rows that repeat an earlier row under a key
def drop_repeats(df, key_columns, order_columns, eligible=None):
    """
    Description:
    - Within each group of eligible rows sharing key_columns, keep the first row by order_columns; drop the rest.
    - Surviving rows keep their original positions.

    Input arguments:
        df (pandas.DataFrame): Table to deduplicate.
        key_columns (list[str]): Columns that define a duplicate.
        order_columns (list[str]): Columns deciding which row is kept (ascending), e.g. ["service_request_id"].
        eligible (pandas.Series): Rows that may be grouped; all rows if None.

    Return:
        pandas.DataFrame: table without the repeated rows (raises ValueError if the row index is not unique).
    """
    # Rows are dropped by index label, so every label must be unique
    if not df.index.is_unique:
        raise ValueError("Duplicate checks need a unique row index.")
    # Only eligible rows can be grouped
    candidates = df if eligible is None else df[eligible]
    # Rows that share their key with another row
    grouped = candidates[candidates.duplicated(subset=key_columns, keep=False)]
    # Sort each group by the order columns
    ordered = grouped.sort_values(order_columns, kind="stable")
    # All but the first row of each group
    repeated = ordered.index[ordered.duplicated(subset=key_columns, keep="first")]
    # Drop them; the other rows keep their positions
    return df.drop(index=repeated)


# Function to remove exact copies of 311 requests (R1)
def dedupe_311_exact(requests):
    """
    Description:
    - Rows identical in every field except object_id and service_request_id are one request; keep the smallest
      service_request_id (compared as integers). Runs on the values as read.

    Input arguments:
        requests (pandas.DataFrame): 311 table as read (text), standardized names.

    Return:
        pandas.DataFrame: table without the copies.
    """
    # Every field except the two IDs
    keys = [column for column in requests.columns if column not in ("object_id", "service_request_id")]
    # Compare the IDs as integers
    order = requests.assign(request_number=parse_integers(requests["service_request_id"], "service_request_id"))
    kept = drop_repeats(order, keys, ["request_number"])
    # Return the kept rows without the helper column
    return requests.loc[kept.index]


# Function to remove repeated 311 reports of one issue on one local day (R2)
def dedupe_311_same_day(requests, timezone):
    """
    Description:
    - Requests with the same service_name, service_type, identical point and local calendar day of
      requested_datetime are one issue; keep the earliest, then the smallest service_request_id.
    - Information requests and rows with a blank key are never grouped.

    Input arguments:
        requests (pandas.DataFrame): Typed 311 table (UTC datetimes, float coordinates, normalized labels).
        timezone (str): Local time zone, e.g. "America/New_York".

    Return:
        pandas.DataFrame: table without the repeated reports.
    """
    # Only rows with every key field present
    complete = (~blank_values(requests["service_name"]) & ~blank_values(requests["service_type"])
                & requests["latitude"].notna() & requests["longitude"].notna()
                & requests["requested_datetime"].notna())
    # Information requests are never grouped
    eligible = complete & requests["service_name"].ne(INFORMATION_REQUEST)
    # Local calendar day of each request
    keyed = requests.assign(local_day=requests["requested_datetime"].dt.tz_convert(timezone).dt.date)
    # Keep the earliest request, then the smallest ID
    kept = drop_repeats(keyed, ["service_name", "service_type", "latitude", "longitude", "local_day"],
                        ["requested_datetime", "service_request_id"], eligible)
    # Return the kept rows without the helper column
    return requests.loc[kept.index]


# Function to test whether every pair of points lies within a distance
def within_spread(lat, lon, max_spread_m):
    """
    Description:
    - True if the maximum pairwise haversine distance of the points is <= max_spread_m.

    Input arguments:
        lat (array-like): Latitudes in degrees.
        lon (array-like): Longitudes in degrees.
        max_spread_m (float): Maximum spread in metres, e.g. 100.

    Return:
        bool: whether the whole group lies within the spread.
    """
    # Every pair of points within the spread
    query_index, _, _ = pairs_within(build_tree(lat, lon), lat, lon, max_spread_m, len(lat))
    # True only if all pairs are included
    return len(query_index) == len(lat) ** 2


# Function to merge duplicate Yelp listings (R3)
def dedupe_businesses(business, keys, max_spread_m):
    """
    Description:
    - Listings with the same original name, address and ZIP are one business if every member has a valid point
      and the whole group lies within max_spread_m (no chaining); a blank key field, or an address with no letter
      or digit, never forms a group.
    - Keep is_open = 1, then the higher review_count, then the smallest business_id; review_count is not combined.

    Input arguments:
        business (pandas.DataFrame): Businesses with cleaned coordinates.
        keys (pandas.DataFrame): Original name, address and zip_code, aligned with business by index (rows not in
            business are ignored).
        max_spread_m (float): Maximum spread of a group in metres, e.g. 100.

    Return:
        tuple: (businesses without the removed listings, {removed business_id: kept business_id}).
    """
    key_columns = ["name", "address", "zip_code"]
    # Keys of the businesses still present
    keys = keys.loc[business.index]
    # A blank key field or an address without a letter or digit forms no group
    valid_key = ~(blank_values(keys["name"]) | blank_values(keys["address"]) | blank_values(keys["zip_code"])
                  | ~keys["address"].astype(str).str.contains(r"[^\W_]", regex=True))
    # Listings that share a valid key with another listing
    grouped = keys[valid_key & keys.duplicated(subset=key_columns, keep=False)]
    id_map = {}
    for _, group in grouped.groupby(key_columns, sort=True):
        members = business.loc[group.index]
        # Every member needs a valid point
        if members["latitude"].isna().any() or members["longitude"].isna().any():
            continue
        # The whole group must lie within the spread
        if not within_spread(members["latitude"].to_numpy(), members["longitude"].to_numpy(), max_spread_m):
            continue
        # Keep the open listing, then more reviews, then the smallest ID
        ranked = members.sort_values(["is_open", "review_count", "business_id"], ascending=[False, False, True],
                                     kind="stable")
        kept_id = ranked["business_id"].iloc[0]
        # Map each removed listing to the kept one
        id_map.update({removed_id: kept_id for removed_id in ranked["business_id"].iloc[1:]})
    # Drop the removed listings
    return business[~business["business_id"].isin(id_map)], id_map


# Function to remove exact copies of reviews (R4)
def dedupe_reviews_exact(reviews):
    """
    Description:
    - Reviews identical in every field except review_id (business_id included) are one review; keep the smallest
      review_id. Runs on the values as read, before relinking.
    - The text is compared only among reviews that already match on every other field (same result, less memory).

    Input arguments:
        reviews (pandas.DataFrame): Reviews as read, standardized names.

    Return:
        pandas.DataFrame: reviews without the copies.
    """
    # Every field except review_id
    keys = [column for column in reviews.columns if column != "review_id"]
    # Compare the text only among rows equal in every other field
    candidates = reviews.duplicated(subset=[column for column in keys if column != "text"], keep=False)
    # Keep the smallest review_id
    return drop_repeats(reviews, keys, ["review_id"], candidates)


# Function to link reviews of removed listings to the kept listing
def remap_reviews(reviews, id_map):
    """
    Description:
    - Replace each removed business_id by its kept business_id; nothing else changes.

    Input arguments:
        reviews (pandas.DataFrame): Reviews.
        id_map (dict): {removed business_id: kept business_id} from dedupe_businesses.

    Return:
        pandas.DataFrame: reviews with relinked business_id.
    """
    return reviews.assign(business_id=reviews["business_id"].replace(id_map))
