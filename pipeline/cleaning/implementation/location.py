"""
Description:
- Location cleaning: coordinate checks, 5-digit ZIP format, and the outside-Philadelphia flag and removal for
  businesses.
"""

import numpy as np
import pandas as pd

from pipeline.common import build_tree, nearest_distance_m

ZIP_PATTERN = r"[0-9]{5}(?![0-9])"


# Function to build one row of the location report
def check_row(check, changed=pd.NA, newly_missing=pd.NA, already_missing=pd.NA, flagged=pd.NA):
    """
    Description:
    - Counts of one check; a count that does not apply to the check stays missing.

    Input arguments:
        check (str): Check name, e.g. "coordinates: zero".
        changed (int): Values changed.
        newly_missing (int): Values made missing by the check.
        already_missing (int): Values missing before the check.
        flagged (int): Rows flagged.

    Return:
        dict: check, changed_count, newly_missing_count, already_missing_count, flagged_count.
    """
    return {"check": check, "changed_count": changed, "newly_missing_count": newly_missing,
            "already_missing_count": already_missing, "flagged_count": flagged}


# Function to test which points lie inside latitude and longitude bounds
def inside_bounds(lat, lon, bounds):
    """
    Description:
    - True where both coordinates lie within their bounds (inclusive).

    Input arguments:
        lat (pandas.Series): Latitudes.
        lon (pandas.Series): Longitudes.
        bounds (dict): {"lat": (min, max), "lon": (min, max)}.

    Return:
        pandas.Series: boolean per row (False for missing values).
    """
    return lat.between(*bounds["lat"]) & lon.between(*bounds["lon"])


# Function to clean latitude and longitude
def clean_coordinates(df, lat_col, lon_col, swap_bounds):
    """
    Description:
    - (1) Parse to numbers; a non-numeric, infinite or half-present pair becomes missing.
    - (2) Swap a pair back if it is outside swap_bounds and the reversed pair is inside.
    - (3) A pair outside lat [-90, 90] or lon [-180, 180] becomes missing.
    - (4) A pair with a 0 in either coordinate becomes missing. Rows are always kept.

    Input arguments:
        df (pandas.DataFrame): Table with the two coordinate columns (text or numbers).
        lat_col (str): Latitude column, e.g. "latitude".
        lon_col (str): Longitude column, e.g. "longitude".
        swap_bounds (dict): {"lat": (min, max), "lon": (min, max)}.

    Return:
        tuple: (table with float coordinates, report rows of the four checks).
    """
    raw_lat, raw_lon = df[lat_col], df[lon_col]
    # Find blank values
    blank_lat = raw_lat.isna() | raw_lat.astype(str).str.strip().eq("")
    blank_lon = raw_lon.isna() | raw_lon.astype(str).str.strip().eq("")
    # Parse to numbers; unparseable values become missing
    lat = pd.to_numeric(raw_lat.where(~blank_lat), errors="coerce").astype(float)
    lon = pd.to_numeric(raw_lon.where(~blank_lon), errors="coerce").astype(float)
    # Pairs missing before the checks
    already_missing = blank_lat & blank_lon
    # Check 1: a non-numeric, infinite or half-present pair becomes missing
    invalid = ~(np.isfinite(lat) & np.isfinite(lon))
    lat, lon = lat.where(~invalid), lon.where(~invalid)
    rows = [check_row("coordinates: parse", newly_missing=int((invalid & ~already_missing).sum()),
                      already_missing=int(already_missing.sum()))]

    # Check 2: swap back a pair that fits the bounds only when reversed
    swapped = lat.notna() & ~inside_bounds(lat, lon, swap_bounds) & inside_bounds(lon, lat, swap_bounds)
    lat, lon = lat.where(~swapped, lon), lon.where(~swapped, lat)
    rows.append(check_row("coordinates: swapped", changed=int(swapped.sum())))

    # Check 3: a pair outside the valid range becomes missing
    out_of_range = lat.notna() & ~(lat.between(-90, 90) & lon.between(-180, 180))
    lat, lon = lat.where(~out_of_range), lon.where(~out_of_range)
    rows.append(check_row("coordinates: valid range", newly_missing=int(out_of_range.sum())))

    # Check 4: a pair with a zero coordinate becomes missing
    zero = lat.notna() & ((lat == 0) | (lon == 0))
    lat, lon = lat.where(~zero), lon.where(~zero)
    rows.append(check_row("coordinates: zero", newly_missing=int(zero.sum())))
    return df.assign(**{lat_col: lat, lon_col: lon}), rows


# Function to put ZIP codes in 5-digit format
def clean_zip(zips):
    """
    Description:
    - Trim; if the first 5 characters are ASCII digits and the 6th is absent or not a digit, keep the first 5.
    - Any other non-blank value becomes missing; blank values stay as they are. Format only.

    Input arguments:
        zips (pandas.Series): ZIP codes as text, e.g. "19103-1234".

    Return:
        tuple: (cleaned ZIP codes as text, report row), e.g. "19103-1234" -> "19103", "191035" -> missing.
    """
    # Blank values stay as they are
    blank = zips.isna() | zips.astype(str).str.strip().eq("")
    # Trim the other values
    stripped = zips.where(blank, zips.astype(str).str.strip())
    # Valid: 5 ASCII digits not followed by another digit
    valid = ~blank & stripped.str.match(ZIP_PATTERN).fillna(False).astype(bool)
    # Keep the first 5 digits; invalid values become missing
    cleaned = zips.where(blank, stripped.str[:5].where(valid))
    # Valid ZIP codes changed by the format rule
    changed = valid & (cleaned != zips)
    row = check_row("zip_code: 5-digit format", changed=int(changed.sum()), newly_missing=int((~blank & ~valid).sum()),
                    already_missing=int(blank.sum()))
    return cleaned, row


# Function to flag businesses far from every 311 request
def flag_outside_philadelphia(business, reference_lat, reference_lon, max_distance_m):
    """
    Description:
    - outside_philadelphia is True if the business point is more than max_distance_m from every reference point,
      False otherwise, and missing if it cannot be evaluated (no valid point or no reference). Coordinates and
      rows are kept.

    Input arguments:
        business (pandas.DataFrame): Businesses with cleaned latitude and longitude.
        reference_lat (array-like): Latitudes of the valid 311 points.
        reference_lon (array-like): Longitudes of the valid 311 points.
        max_distance_m (float): Distance in metres, e.g. 1000.

    Return:
        tuple: (businesses with the new column outside_philadelphia, report row).
    """
    # Businesses with a valid point
    has_point = (business["latitude"].notna() & business["longitude"].notna()).to_numpy()
    # Missing unless it can be evaluated
    flag = pd.array([pd.NA] * len(business), dtype="boolean")
    # Flag a point farther than the limit from its nearest 311 point
    if has_point.any() and len(reference_lat):
        distance_m = nearest_distance_m(build_tree(reference_lat, reference_lon),
                                        business["latitude"].to_numpy()[has_point],
                                        business["longitude"].to_numpy()[has_point])
        flag[has_point] = distance_m > max_distance_m
    # Add the flag as a new column
    flagged = business.assign(outside_philadelphia=pd.Series(flag, index=business.index))
    row = check_row("outside_philadelphia", flagged=int(flag.sum()), already_missing=int(flag.isna().sum()))
    return flagged, row


# Function to remove the businesses flagged as outside Philadelphia
def remove_outside_philadelphia(business):
    """
    Description:
    - Drop the rows flagged True and the outside_philadelphia column; a row with a missing flag (no valid point)
      stays for the missing-value step.

    Input arguments:
        business (pandas.DataFrame): Result of flag_outside_philadelphia.

    Return:
        pandas.DataFrame: the other businesses in their original order, without the flag column.
    """
    # Keep every row not flagged True
    inside = ~business["outside_philadelphia"].fillna(False).astype(bool)
    return business.loc[inside].drop(columns="outside_philadelphia")
