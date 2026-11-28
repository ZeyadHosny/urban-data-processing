"""
Description:
- Radius evidence: distances between 311 and Yelp points with the same address, and Strategy A coverage per radius.
"""

import pandas as pd

from pipeline.common import haversine_m

NON_ALPHANUMERIC = r"[^A-Z0-9]+"


# Function to normalize addresses for the comparison
def normalize_address(addresses):
    """
    Description:
    - Uppercase, every run of characters other than A-Z and 0-9 becomes one space, ends trimmed.
    - Used only for this comparison; stored addresses are not changed.

    Input arguments:
        addresses (pandas.Series): Addresses, e.g. "1500 Market St.".

    Return:
        pandas.Series: normalized addresses, e.g. "1500 MARKET ST".
    """
    return addresses.str.upper().str.replace(NON_ALPHANUMERIC, " ", regex=True).str.strip()


# Function to pair complaints and businesses that share an address
def same_address_pairs(requests, businesses):
    """
    Description:
    - Every (complaint, business) pair with the same non-empty normalized address, with the distance between their
      points.

    Input arguments:
        requests (pandas.DataFrame): Cleaned 311 requests with address, latitude, longitude.
        businesses (pandas.DataFrame): Businesses with address, latitude, longitude.

    Return:
        pandas.DataFrame: columns address, distance_m, one row per pair.
    """
    # Normalized address and point of each complaint and business
    sides = []
    for table in (requests, businesses):
        side = pd.DataFrame({"address": normalize_address(table["address"].fillna("")).to_numpy(),
                             "latitude": table["latitude"].to_numpy(), "longitude": table["longitude"].to_numpy()})
        sides.append(side[side["address"] != ""])
    # Pair every complaint with every business at the same address
    pairs = sides[0].merge(sides[1], on="address", suffixes=("_311", "_yelp"))
    distance_m = haversine_m(pairs["latitude_311"], pairs["longitude_311"], pairs["latitude_yelp"],
                             pairs["longitude_yelp"])
    return pd.DataFrame({"address": pairs["address"], "distance_m": distance_m})


# Function to summarize the evidence for each radius
def radius_evidence(requests, businesses, links, radii):
    """
    Description:
    - Per radius: same-address pairs within it, addresses whose median pair distance is within it, complaints with
      at least one business within it and Strategy A pairs within it.
    - Spatial counts come from the Strategy A links, so every radius must not exceed the radius of those links.

    Input arguments:
        requests (pandas.DataFrame): Cleaned 311 requests with address, latitude, longitude.
        businesses (pandas.DataFrame): Businesses with address, latitude, longitude.
        links (pandas.DataFrame): Strategy A links with service_request_id, distance_m.
        radii (list[float]): Radii in metres, e.g. [25, 50, 100, 150, 200].

    Return:
        tuple: (table with columns radius_m, same_address_pairs_within, same_addresses_within,
            complaints_with_business, spatial_pairs; {"pairs": same-address pairs, "addresses": shared addresses}).
    """
    pairs = same_address_pairs(requests, businesses)
    # Median pair distance of each shared address
    medians = pairs.groupby("address")["distance_m"].median()
    rows = []
    for radius in radii:
        # Strategy A links within this radius
        within = links["distance_m"] <= radius
        rows.append({"radius_m": radius, "same_address_pairs_within": int((pairs["distance_m"] <= radius).sum()),
                     "same_addresses_within": int((medians <= radius).sum()),
                     "complaints_with_business": int(links.loc[within, "service_request_id"].nunique()),
                     "spatial_pairs": int(within.sum())})
    return pd.DataFrame(rows), {"pairs": len(pairs), "addresses": len(medians)}
