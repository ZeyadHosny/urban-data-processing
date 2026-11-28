"""
Description:
- Run the pipeline: python run.py
- Implemented so far: Phase 1 (acquisition) and the Phase 2 cleaning stage.
"""

import math
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd

from pipeline.acquisition import check_layout, compare_311_columns, compare_311_yelp, inventory, scan_json_lines
from pipeline.cleaning import (clean_coordinates, clean_zip, consistent_labels, dedupe_311_exact, dedupe_311_same_day,
                               dedupe_businesses, dedupe_reviews_exact, drop_dependent_reviews, filter_philadelphia,
                               flag_outside_philadelphia, handle_missing, load_fixed_labels, load_missing_rules,
                               read_reviews_for, remap_reviews, time_coverage)
from pipeline.common import (check_unique_key, load_column_names, log_step, parse_datetimes, parse_integers, run_timed,
                             save_parquet, standardize_column_names, write_table)

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "results" / "tables"
FILE_311 = RAW / "Philadelphia_311_2025.csv"
YELP_FILES = {name: RAW / "yelp_dataset" / f"yelp_academic_dataset_{name}.json"
              for name in ("business", "review", "tip", "checkin", "user")}
COLUMN_NAMES = ROOT / "pipeline" / "common" / "column_names.csv"
COMPLAINT_LABELS = ROOT / "pipeline" / "cleaning" / "complaint_labels.csv"
MISSING_VALUE_RULES = ROOT / "pipeline" / "cleaning" / "missing_value_rules.csv"

LABEL_SIMILARITY_THRESHOLD = 0.95
SWAP_BOUNDS = {"lat": (39.87433, 40.13702), "lon": (-75.27983, -74.95795)}
OUTSIDE_PHILADELPHIA_M = 1000
MAX_DUPLICATE_SPREAD_M = 100
LOCAL_TIMEZONE = "America/New_York"
REVIEW_CHUNK_SIZE = 100_000
MEMORY_SAMPLE_SECONDS = 0.1

DATETIME_COLUMNS_311 = ("requested_datetime", "updated_datetime", "expected_datetime", "closed_datetime")


# Function to check the run parameters
def check_parameters():
    """
    Description:
    - Distances and the sampling interval are positive finite numbers, the chunk size a positive integer, the swap
      bounds increasing valid coordinates and the time zone a known name.

    Input arguments:
        None.

    Return:
        None (raises ValueError naming the first invalid parameter).
    """
    for name in ("OUTSIDE_PHILADELPHIA_M", "MAX_DUPLICATE_SPREAD_M", "MEMORY_SAMPLE_SECONDS"):
        value = globals()[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not (math.isfinite(value) and value > 0):
            raise ValueError(f"{name} must be a positive finite number, got {value!r}.")
    if isinstance(REVIEW_CHUNK_SIZE, bool) or not isinstance(REVIEW_CHUNK_SIZE, int) or REVIEW_CHUNK_SIZE < 1:
        raise ValueError(f"REVIEW_CHUNK_SIZE must be a positive integer, got {REVIEW_CHUNK_SIZE!r}.")
    for axis, limit in (("lat", 90), ("lon", 180)):
        bounds = SWAP_BOUNDS.get(axis, ())
        numeric = len(bounds) == 2 and all(isinstance(value, (int, float)) and math.isfinite(value) for value in bounds)
        if not (numeric and -limit <= bounds[0] < bounds[1] <= limit):
            raise ValueError(f"SWAP_BOUNDS[{axis!r}] must be two increasing values within +/-{limit}.")
    try:
        ZoneInfo(LOCAL_TIMEZONE)
    except (ZoneInfoNotFoundError, ValueError, TypeError) as error:
        raise ValueError(f"LOCAL_TIMEZONE is not a known time zone: {LOCAL_TIMEZONE!r}.") from error


# Function to read and check the configuration files
def load_config():
    """
    Description:
    - Check the run parameters, then read the column names, the fixed complaint labels and the missing-value
      rules; each file is validated.

    Input arguments:
        None.

    Return:
        dict: {"names", "labels", "missing_rules"}.
    """
    check_parameters()
    names = load_column_names(COLUMN_NAMES)
    schemas = {dataset: list(mapping.values()) for dataset, mapping in names.items()}
    schemas["yelp_business"] = schemas["yelp_business"] + ["outside_philadelphia"]
    return {"names": names, "labels": load_fixed_labels(COMPLAINT_LABELS, LABEL_SIMILARITY_THRESHOLD),
            "missing_rules": load_missing_rules(MISSING_VALUE_RULES, schemas)}


# Function to run Phase 1 (acquisition)
def run_acquisition(raw, processed, tables, file_311, yelp_files):
    """
    Description:
    - Check the data folders, read the 311 CSV as text and scan every Yelp file line by line.
    - Write each table as soon as it is built: the 311 column comparison first, then the inventory and the
      311-Yelp schema comparison.

    Input arguments:
        raw (Path): Raw data folder.
        processed (Path): Processed data folder.
        tables (Path): Result table folder.
        file_311 (Path): The 311 CSV file.
        yelp_files (dict): Yelp file name -> path.

    Return:
        None.
    """
    check_layout(raw, processed, [file_311, *yelp_files.values()])
    raw_311 = pd.read_csv(file_311, dtype=str, keep_default_na=False)
    write_table(compare_311_columns(list(raw_311.columns)), tables / "schema_311_columns.csv")
    yelp_scans = {}
    for name, path in yelp_files.items():
        print(f"Scanning {path.name} ...")
        yelp_scans[name] = scan_json_lines(path)
    write_table(inventory(file_311, raw_311, yelp_files, yelp_scans), tables / "inventory.csv")
    write_table(compare_311_yelp(list(raw_311.columns), yelp_scans), tables / "schema_311_vs_yelp.csv")
    print("Wrote schema_311_columns.csv, inventory.csv, schema_311_vs_yelp.csv")


# Function to clean the 311 requests
def clean_requests(config, log, reports):
    """
    Description:
    - Names, exact copies, types, complaint types, location, same-day repeats, missing values.

    Input arguments:
        config (dict): Result of load_config.
        log (list): Step counts; rows are appended.
        reports (dict): Report rows per table name; rows are appended.

    Return:
        tuple: (cleaned requests, (latitude, longitude) of the valid 311 points after location cleaning).
    """
    table = "311"
    raw = pd.read_csv(FILE_311, dtype=str, keep_default_na=False)
    requests = log_step(log, table, "standardize column names", raw,
                        standardize_column_names(raw, config["names"][table]))
    del raw
    requests = log_step(log, table, "deduplicate: exact copies", requests, dedupe_311_exact(requests))

    typed = {column: parse_integers(requests[column], column) for column in ("object_id", "service_request_id")}
    typed.update({column: parse_datetimes(requests[column], column, utc=True) for column in DATETIME_COLUMNS_311})
    requests = requests.assign(**typed)

    labelled, label_report = consistent_labels(requests, config["labels"], LABEL_SIMILARITY_THRESHOLD)
    requests = log_step(log, table, "normalize complaint types", requests, labelled)
    reports["complaint_labels"].append(label_report)

    located, coordinate_rows = clean_coordinates(requests, "latitude", "longitude", SWAP_BOUNDS)
    zip_codes, zip_row = clean_zip(located["zip_code"])
    located = located.assign(zip_code=zip_codes)
    requests = log_step(log, table, "clean location fields", requests, located)
    reports["location_checks"] += [{"table": table, **row} for row in coordinate_rows + [zip_row]]
    has_point = requests["latitude"].notna() & requests["longitude"].notna()
    reference = (requests.loc[has_point, "latitude"].to_numpy(), requests.loc[has_point, "longitude"].to_numpy())

    requests = log_step(log, table, "deduplicate: same issue, place and day", requests,
                        dedupe_311_same_day(requests, LOCAL_TIMEZONE))
    cleaned, missing_report = handle_missing(requests, table, config["missing_rules"])
    requests = log_step(log, table, "handle missing values", requests, cleaned)
    reports["missing_values"].append(missing_report)
    return requests, reference


# Function to clean the Yelp businesses
def clean_businesses(config, log, reports, reference):
    """
    Description:
    - Names, study-area scope, location and outside flag, duplicate listings, missing values.

    Input arguments:
        config (dict): Result of load_config.
        log (list): Step counts; rows are appended.
        reports (dict): Report rows per table name; rows are appended.
        reference (tuple): (latitude, longitude) of the valid 311 points.

    Return:
        tuple: (cleaned businesses, business_id values in scope before deduplication, {removed id: kept id}).
    """
    table = "yelp_business"
    raw = pd.read_json(YELP_FILES["business"], lines=True, dtype=False)
    business = log_step(log, table, "standardize column names", raw,
                        standardize_column_names(raw, config["names"][table]))
    del raw
    business = log_step(log, table, "scope filter", business, filter_philadelphia(business))
    scope_ids = set(business["business_id"])
    keys = business[["name", "address", "zip_code"]]

    located, coordinate_rows = clean_coordinates(business, "latitude", "longitude", SWAP_BOUNDS)
    zip_codes, zip_row = clean_zip(located["zip_code"])
    located, flag_row = flag_outside_philadelphia(located.assign(zip_code=zip_codes), *reference,
                                                  OUTSIDE_PHILADELPHIA_M)
    business = log_step(log, table, "clean location fields", business, located)
    reports["location_checks"] += [{"table": table, **row} for row in coordinate_rows + [zip_row, flag_row]]

    deduplicated, id_map = dedupe_businesses(business, keys, MAX_DUPLICATE_SPREAD_M)
    business = log_step(log, table, "deduplicate: duplicate listings", business, deduplicated)
    cleaned, missing_report = handle_missing(business, table, config["missing_rules"])
    business = log_step(log, table, "handle missing values", business, cleaned)
    reports["missing_values"].append(missing_report)
    return business, scope_ids, id_map


# Function to clean the Yelp reviews
def clean_reviews(config, log, reports, business, scope_ids, id_map):
    """
    Description:
    - Selection of in-scope reviews (chunked read), names, exact copies, relinking and dates, missing values and
      removal of reviews whose business was removed.

    Input arguments:
        config (dict): Result of load_config.
        log (list): Step counts; rows are appended.
        reports (dict): Report rows per table name; rows are appended.
        business (pandas.DataFrame): Cleaned businesses.
        scope_ids (set[str]): business_id values in scope before deduplication.
        id_map (dict): {removed business_id: kept business_id}.

    Return:
        pandas.DataFrame: cleaned reviews.
    """
    table = "yelp_reviews"
    reviews, records_read = read_reviews_for(YELP_FILES["review"], scope_ids, REVIEW_CHUNK_SIZE)
    log_step(log, table, "review selection", (records_read, reviews.shape[1]), reviews)
    reviews = log_step(log, table, "standardize column names", reviews,
                       standardize_column_names(reviews, config["names"][table]))
    reviews = log_step(log, table, "deduplicate: exact copies", reviews, dedupe_reviews_exact(reviews))
    reviews = remap_reviews(reviews, id_map)
    reviews = reviews.assign(review_datetime=parse_datetimes(reviews["review_datetime"], "review_datetime", utc=False))
    rows_before = reviews.shape
    reviews, missing_report = handle_missing(reviews, table, config["missing_rules"])
    reviews = drop_dependent_reviews(reviews, business)
    log_step(log, table, "handle missing values (incl. reviews of removed businesses)", rows_before, reviews)
    reports["missing_values"].append(missing_report)
    return reviews


# Function to run the Phase 2 cleaning stage
def run_loading_and_cleaning(config, log, processed, tables):
    """
    Description:
    - Clean the 311, business and review tables; write the cleaning reports and the time coverage; save the
      cleaned requests and reviews.

    Input arguments:
        config (dict): Result of load_config.
        log (list): Step counts; rows are appended.
        processed (Path): Processed data folder.
        tables (Path): Result table folder.

    Return:
        tuple: (requests, business, reviews), all cleaned.
    """
    reports = {"location_checks": [], "missing_values": [], "complaint_labels": []}
    requests, reference = clean_requests(config, log, reports)
    business, scope_ids, id_map = clean_businesses(config, log, reports, reference)
    reviews = clean_reviews(config, log, reports, business, scope_ids, id_map)

    write_table(time_coverage(business, reviews, requests), tables / "time_coverage.csv")
    write_table(pd.DataFrame(reports["location_checks"]), tables / "location_checks.csv")
    write_table(pd.concat(reports["missing_values"], ignore_index=True), tables / "missing_values.csv")
    write_table(pd.concat(reports["complaint_labels"], ignore_index=True), tables / "complaint_labels.csv")

    check_unique_key(requests, ["service_request_id"], "requests_clean")
    check_unique_key(reviews, ["review_id"], "reviews_clean")
    if not reviews["business_id"].isin(business["business_id"]).all():
        raise ValueError("reviews_clean: business_id values missing from the cleaned businesses.")
    save_parquet(requests, processed / "requests_clean.parquet")
    save_parquet(reviews, processed / "reviews_clean.parquet")
    print("Wrote time_coverage.csv, location_checks.csv, missing_values.csv, complaint_labels.csv")
    return requests, business, reviews


# Function to run the full pipeline
def main():
    """
    Description:
    - Validate the configuration, run every implemented phase in order and print the runtime and peak memory of
      each stage and the step counts.
    - runtime.csv and step_counts.csv are written once all their stages are implemented.

    Input arguments:
        None.

    Return:
        None.
    """
    config = load_config()
    runtime, log = [], []
    run_timed("acquisition", runtime, MEMORY_SAMPLE_SECONDS, run_acquisition, RAW, PROCESSED, TABLES, FILE_311,
              YELP_FILES)
    run_timed("loading_and_cleaning", runtime, MEMORY_SAMPLE_SECONDS, run_loading_and_cleaning, config, log,
              PROCESSED, TABLES)
    print(pd.DataFrame(log).to_string(index=False))
    for row in runtime:
        print(f"{row['stage']}: {row['runtime_seconds']} s, peak memory {row['peak_memory_mb']} MB")


if __name__ == "__main__":
    main()
