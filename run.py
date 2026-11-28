"""
Description:
- Run the pipeline: python run.py
- Implemented so far: Phase 1 (acquisition) and Phase 2 (cleaning and enrichment).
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
from pipeline.common import (check_unique_key, clear_stem_cache, load_column_names, log_step, parse_datetimes,
                             parse_integers, run_timed, save_parquet, standardize_column_names, to_json_text,
                             write_table)
from pipeline.enrichment import (category_groups, category_labels, normalize_categories, review_keywords,
                                 summarize_complaints)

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
MIN_DF = 5
TOP_KEYWORDS = 10
MEMORY_SAMPLE_SECONDS = 0.1

DATETIME_COLUMNS_311 = ("requested_datetime", "updated_datetime", "expected_datetime", "closed_datetime")


# Function to check the run parameters
def check_parameters():
    """
    Description:
    - Distances and the sampling interval are positive finite numbers, the chunk size and keyword settings
      positive integers, the swap bounds increasing valid coordinates and the time zone a known name.

    Input arguments:
        None.

    Return:
        None (raises ValueError naming the first invalid parameter).
    """
    # Distances and the sampling interval: positive finite numbers
    for name in ("OUTSIDE_PHILADELPHIA_M", "MAX_DUPLICATE_SPREAD_M", "MEMORY_SAMPLE_SECONDS"):
        value = globals()[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not (math.isfinite(value) and value > 0):
            raise ValueError(f"{name} must be a positive finite number, got {value!r}.")
    # Chunk size and keyword settings: positive integers
    for name in ("REVIEW_CHUNK_SIZE", "MIN_DF", "TOP_KEYWORDS"):
        value = globals()[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    # Swap bounds: two increasing valid values per axis
    for axis, limit in (("lat", 90), ("lon", 180)):
        bounds = SWAP_BOUNDS.get(axis, ())
        numeric = len(bounds) == 2 and all(isinstance(value, (int, float)) and math.isfinite(value) for value in bounds)
        if not (numeric and -limit <= bounds[0] < bounds[1] <= limit):
            raise ValueError(f"SWAP_BOUNDS[{axis!r}] must be two increasing values within +/-{limit}.")
    # Time zone: a known name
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
    # Column lists for the rule check; businesses gain outside_philadelphia
    schemas = {dataset: list(mapping.values()) for dataset, mapping in names.items()}
    schemas["yelp_business"] = schemas["yelp_business"] + ["outside_philadelphia"]
    # Read and check the fixed labels and the missing-value rules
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
    # Check the folders and raw files
    check_layout(raw, processed, [file_311, *yelp_files.values()])
    # Read the 311 file as text
    raw_311 = pd.read_csv(file_311, dtype=str, keep_default_na=False)
    # Write the column comparison first
    write_table(compare_311_columns(list(raw_311.columns)), tables / "schema_311_columns.csv")
    yelp_scans = {}
    # Scan every Yelp file line by line
    for name, path in yelp_files.items():
        print(f"Scanning {path.name} ...")
        yelp_scans[name] = scan_json_lines(path)
    # Write the inventory and the 311-Yelp comparison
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
    # Read as text and standardize the column names
    raw = pd.read_csv(FILE_311, dtype=str, keep_default_na=False)
    requests = log_step(log, table, "standardize column names", raw,
                        standardize_column_names(raw, config["names"][table]))
    # Release the raw copy
    del raw
    # Remove exact copies before any value changes
    requests = log_step(log, table, "deduplicate: exact copies", requests, dedupe_311_exact(requests))

    # IDs to Int64, datetimes to UTC
    typed = {column: parse_integers(requests[column], column) for column in ("object_id", "service_request_id")}
    typed.update({column: parse_datetimes(requests[column], column, utc=True) for column in DATETIME_COLUMNS_311})
    requests = requests.assign(**typed)

    # Normalize the complaint types
    labelled, label_report = consistent_labels(requests, config["labels"], LABEL_SIMILARITY_THRESHOLD)
    requests = log_step(log, table, "normalize complaint types", requests, labelled)
    reports["complaint_labels"].append(label_report)

    # Clean the coordinates and ZIP codes
    located, coordinate_rows = clean_coordinates(requests, "latitude", "longitude", SWAP_BOUNDS)
    zip_codes, zip_row = clean_zip(located["zip_code"])
    located = located.assign(zip_code=zip_codes)
    requests = log_step(log, table, "clean location fields", requests, located)
    reports["location_checks"] += [{"table": table, **row} for row in coordinate_rows + [zip_row]]
    # Keep the valid points as the reference for the business flag
    has_point = requests["latitude"].notna() & requests["longitude"].notna()
    reference = (requests.loc[has_point, "latitude"].to_numpy(), requests.loc[has_point, "longitude"].to_numpy())

    # Remove repeats of one issue, place and local day
    requests = log_step(log, table, "deduplicate: same issue, place and day", requests,
                        dedupe_311_same_day(requests, LOCAL_TIMEZONE))
    # Apply the missing-value rules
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
    # Read the business records as stored and standardize the column names
    raw = pd.read_json(YELP_FILES["business"], lines=True, dtype=False)
    business = log_step(log, table, "standardize column names", raw,
                        standardize_column_names(raw, config["names"][table]))
    # Release the raw copy
    del raw
    # Keep the study area
    business = log_step(log, table, "scope filter", business, filter_philadelphia(business))
    # In-scope IDs select the reviews; the original keys serve the duplicate check
    scope_ids = set(business["business_id"])
    keys = business[["name", "address", "zip_code"]]

    # Clean the location fields and flag businesses far from every 311 point
    located, coordinate_rows = clean_coordinates(business, "latitude", "longitude", SWAP_BOUNDS)
    zip_codes, zip_row = clean_zip(located["zip_code"])
    located, flag_row = flag_outside_philadelphia(located.assign(zip_code=zip_codes), *reference,
                                                  OUTSIDE_PHILADELPHIA_M)
    business = log_step(log, table, "clean location fields", business, located)
    reports["location_checks"] += [{"table": table, **row} for row in coordinate_rows + [zip_row, flag_row]]

    # Merge duplicate listings
    deduplicated, id_map = dedupe_businesses(business, keys, MAX_DUPLICATE_SPREAD_M)
    business = log_step(log, table, "deduplicate: duplicate listings", business, deduplicated)
    # Apply the missing-value rules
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
    # Read the reviews of in-scope businesses in chunks
    reviews, records_read = read_reviews_for(YELP_FILES["review"], scope_ids, REVIEW_CHUNK_SIZE)
    log_step(log, table, "review selection", (records_read, reviews.shape[1]), reviews)
    # Standardize the names, then remove exact copies before relinking
    reviews = log_step(log, table, "standardize column names", reviews,
                       standardize_column_names(reviews, config["names"][table]))
    reviews = log_step(log, table, "deduplicate: exact copies", reviews, dedupe_reviews_exact(reviews))
    # Link reviews of removed listings to the kept listing
    reviews = remap_reviews(reviews, id_map)
    # Parse the review dates
    reviews = reviews.assign(review_datetime=parse_datetimes(reviews["review_datetime"], "review_datetime", utc=False))
    # Apply the missing-value rules, then drop reviews of removed businesses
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
    # Clean the three tables in order
    requests, reference = clean_requests(config, log, reports)
    business, scope_ids, id_map = clean_businesses(config, log, reports, reference)
    reviews = clean_reviews(config, log, reports, business, scope_ids, id_map)

    # Write the time coverage and the cleaning reports
    write_table(time_coverage(business, reviews, requests), tables / "time_coverage.csv")
    write_table(pd.DataFrame(reports["location_checks"]), tables / "location_checks.csv")
    write_table(pd.concat(reports["missing_values"], ignore_index=True), tables / "missing_values.csv")
    write_table(pd.concat(reports["complaint_labels"], ignore_index=True), tables / "complaint_labels.csv")

    # Check the keys and review links before saving
    check_unique_key(requests, ["service_request_id"], "requests_clean")
    check_unique_key(reviews, ["review_id"], "reviews_clean")
    if not reviews["business_id"].isin(business["business_id"]).all():
        raise ValueError("reviews_clean: business_id values missing from the cleaned businesses.")
    # Save the cleaned requests and reviews
    save_parquet(requests, processed / "requests_clean.parquet")
    save_parquet(reviews, processed / "reviews_clean.parquet")
    print("Wrote time_coverage.csv, location_checks.csv, missing_values.csv, complaint_labels.csv")
    return requests, business, reviews


# Function to run the complaint-text stage
def run_complaint_text(requests, log, tables):
    """
    Description:
    - Summarize the complaint descriptions as whole-label n-grams; the table itself is unchanged.

    Input arguments:
        requests (pandas.DataFrame): Cleaned 311 requests.
        log (list): Step counts; one row is appended.
        tables (Path): Result table folder.

    Return:
        None.
    """
    # Count each complaint type as one phrase
    phrases = summarize_complaints(requests)
    # Log the step; the table is unchanged
    log_step(log, "311", "summarize complaint descriptions", requests, requests)
    # Write the phrase table
    write_table(phrases, tables / "complaint_ngrams.csv")
    print(f"Wrote complaint_ngrams.csv: {len(phrases)} phrases")


# Function to run the review-text stage
def run_review_text(reviews, business, log, processed):
    """
    Description:
    - Derive the review keywords of each business, release the stem cache and save the keywords.

    Input arguments:
        reviews (pandas.DataFrame): Cleaned reviews.
        business (pandas.DataFrame): Cleaned businesses.
        log (list): Step counts; one row is appended.
        processed (Path): Processed data folder.

    Return:
        None (raises ValueError if a keyword business_id is repeated or not a cleaned business).
    """
    # Derive the keywords of each business
    keywords = review_keywords(reviews, MIN_DF, TOP_KEYWORDS)
    # Release the stem cache
    clear_stem_cache()
    log_step(log, "review_keywords", "derive review-text feature", reviews, keywords)
    # Check the keys before saving
    check_unique_key(keywords, ["business_id"], "review_keywords")
    if not keywords["business_id"].isin(business["business_id"]).all():
        raise ValueError("review_keywords: business_id values missing from the cleaned businesses.")
    # Save the keywords
    save_parquet(keywords, processed / "review_keywords.parquet")
    # Report the businesses with at least one keyword
    with_keywords = int((keywords["review_keywords"].map(len) > 0).sum())
    print(f"Wrote review_keywords.parquet: {with_keywords:,} of {len(business):,} businesses with keywords")


# Function to count the distinct category labels
def count_category_labels(business):
    """
    Description:
    - Distinct labels after splitting, stripping and case folding.

    Input arguments:
        business (pandas.DataFrame): Businesses with categories.

    Return:
        int: number of distinct labels.
    """
    return len({label for value in business["categories"] for label in category_labels(value)})


# Function to run the business-categories stage
def run_business_categories(business, log, processed, tables):
    """
    Description:
    - Normalize the category labels (string matching), add the category groups and save the enriched businesses
      (attributes and hours as JSON text).
    - Write step_counts.csv with all Phase 2 rows.

    Input arguments:
        business (pandas.DataFrame): Cleaned businesses.
        log (list): Step counts; one row is appended.
        processed (Path): Processed data folder.
        tables (Path): Result table folder.

    Return:
        pandas.DataFrame: enriched businesses (raises ValueError if the business_id values or their order changed).
    """
    # Merge spelling variants of the category labels
    normalized, _ = normalize_categories(business, LABEL_SIMILARITY_THRESHOLD)
    # Add the category groups
    enriched = log_step(log, "yelp_business", "normalize categories", business, category_groups(normalized))
    # Check that the IDs and their order are unchanged
    check_unique_key(enriched, ["business_id"], "businesses_enriched")
    if enriched["business_id"].tolist() != business["business_id"].tolist():
        raise ValueError("businesses_enriched: business_id values or order changed.")
    # Store attributes and hours as JSON text
    stored = enriched.assign(attributes=to_json_text(enriched["attributes"], "attributes"),
                             hours=to_json_text(enriched["hours"], "hours"))
    # Save the enriched businesses and the Phase 2 step counts
    save_parquet(stored, processed / "businesses_enriched.parquet")
    write_table(pd.DataFrame(log), tables / "step_counts.csv")
    # Report the label and group counts
    groups = {group for business_groups in enriched["category_groups"] for group in business_groups}
    print(f"Category labels: {count_category_labels(business):,} -> {count_category_labels(enriched):,}; "
          f"{len(groups)} groups")
    print("Wrote businesses_enriched.parquet, step_counts.csv")
    return enriched


# Function to run the full pipeline
def main():
    """
    Description:
    - Validate the configuration, run every implemented phase in order and print the runtime and peak memory of
      each stage and the step counts.
    - runtime.csv is written once all its stages are implemented.

    Input arguments:
        None.

    Return:
        None.
    """
    # Check the parameters and configuration files
    config = load_config()
    runtime, log = [], []
    # Phase 1: acquisition
    run_timed("acquisition", runtime, MEMORY_SAMPLE_SECONDS, run_acquisition, RAW, PROCESSED, TABLES, FILE_311,
              YELP_FILES)
    # Phase 2: cleaning, then the three enrichment stages
    requests, business, reviews = run_timed("loading_and_cleaning", runtime, MEMORY_SAMPLE_SECONDS,
                                            run_loading_and_cleaning, config, log, PROCESSED, TABLES)
    run_timed("complaint_text", runtime, MEMORY_SAMPLE_SECONDS, run_complaint_text, requests, log, TABLES)
    run_timed("review_text", runtime, MEMORY_SAMPLE_SECONDS, run_review_text, reviews, business, log, PROCESSED)
    # Release the reviews once the keywords are saved
    del reviews
    run_timed("business_categories", runtime, MEMORY_SAMPLE_SECONDS, run_business_categories, business, log,
              PROCESSED, TABLES)
    # Print the step counts, runtimes and peak memory
    print(pd.DataFrame(log).to_string(index=False))
    for row in runtime:
        print(f"{row['stage']}: {row['runtime_seconds']} s, peak memory {row['peak_memory_mb']} MB")


if __name__ == "__main__":
    main()
