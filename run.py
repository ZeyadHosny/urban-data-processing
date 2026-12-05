"""
Description:
- Run the pipeline: python run.py (all phases) or python run.py --from N (phase N and later).
- Phases: 1 acquisition, 2 cleaning and enrichment, 3 integration, 4 analysis.
"""

import argparse
import math
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd

from pipeline.acquisition import check_layout, compare_311_columns, compare_311_yelp, inventory, scan_json_lines
from pipeline.analysis import (cell_counts, density_correlation, group_type_shares, heatmap_row_order,
                               load_heatmap_types, plot_complaint_hexbin, plot_density_correlation,
                               plot_group_type_shares, plot_zip_correlation, plot_zip_hotspots, shared_zips,
                               zip_correlation, zip_counts)
from pipeline.cleaning import (clean_coordinates, clean_zip, consistent_labels, dedupe_311_exact, dedupe_311_same_day,
                               dedupe_businesses, dedupe_reviews_exact, drop_dependent_reviews, filter_philadelphia,
                               flag_outside_philadelphia, handle_missing, load_fixed_labels, load_missing_rules,
                               read_reviews_for, remap_reviews, remove_non_complaints, remove_outside_philadelphia,
                               time_coverage)
from pipeline.common import (check_references, check_unique_key, clear_stem_cache, load_column_names, load_parquet,
                             log_step, parse_datetimes, parse_integers, run_timed, save_parquet, save_plot,
                             standardize_column_names, to_json_text, write_table)
from pipeline.enrichment import (category_groups, category_labels, normalize_categories, review_keywords,
                                 summarize_complaints)
from pipeline.integration import (compare_strategies, fit_label_vectorizer, integrate_complaints, match_types,
                                  match_within, radius_evidence, rank_candidates)

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "results" / "tables"
PLOTS = ROOT / "results" / "plots"
FILE_311 = RAW / "Philadelphia_311_2025.csv"
YELP_FILES = {name: RAW / "yelp_dataset" / f"yelp_academic_dataset_{name}.json"
              for name in ("business", "review", "tip", "checkin", "user")}
COLUMN_NAMES = ROOT / "pipeline" / "common" / "column_names.csv"
COMPLAINT_LABELS = ROOT / "pipeline" / "cleaning" / "complaint_labels.csv"
MISSING_VALUE_RULES = ROOT / "pipeline" / "cleaning" / "missing_value_rules.csv"
HEATMAP_TYPES = ROOT / "pipeline" / "analysis" / "heatmap_complaint_types.csv"

LABEL_SIMILARITY_THRESHOLD = 0.95
SWAP_BOUNDS = {"lat": (39.87433, 40.13702), "lon": (-75.27983, -74.95795)}
OUTSIDE_PHILADELPHIA_M = 1000
MAX_DUPLICATE_SPREAD_M = 100
LOCAL_TIMEZONE = "America/New_York"
REVIEW_CHUNK_SIZE = 100_000
MIN_DF = 5
TOP_KEYWORDS = 10
RADIUS_M = 200
EVIDENCE_RADII_M = (25, 50, 100, 150, 200)
SIMILARITY_TIE_TOLERANCE = 1e-12
MATCH_BATCH_SIZE = 20_000
TOP_ZIPS = 10
HEXBIN_WIDTH_M = 400
MAP_ZIP_LABELS = 5
MEMORY_SAMPLE_SECONDS = 0.1

PHASES = (1, 2, 3, 4)
NON_COMPLAINT_SERVICE_NAMES = ("information request",)
NON_COMPLAINT_SERVICE_TYPES = ("service not needed",)
DATETIME_COLUMNS_311 = ("requested_datetime", "updated_datetime", "expected_datetime", "closed_datetime")
STEP_COUNT_COLUMNS = ["table", "step", "rows_before", "rows_after", "cols_before", "cols_after"]
PHASE2_TABLES = ("311", "yelp_business", "yelp_reviews", "review_keywords")
PHASE3_TABLES = ("strategy_a_links", "strategy_b_mapping", "strategy_c_links", "radius_evidence",
                 "complaints_integrated")


# Function to check the run parameters
def check_parameters():
    """
    Description:
    - Distances and the sampling interval are positive finite numbers; the chunk size, keyword settings, batch
      size and numbers of top and labelled ZIP codes positive integers; the swap bounds increasing valid
      coordinates; the time zone a known name.
    - Each evidence radius is positive and not above RADIUS_M; the tie tolerance is finite and not negative.

    Input arguments:
        None.

    Return:
        None (raises ValueError naming the first invalid parameter).
    """
    # Distances and the sampling interval: positive finite numbers
    for name in ("OUTSIDE_PHILADELPHIA_M", "MAX_DUPLICATE_SPREAD_M", "RADIUS_M", "HEXBIN_WIDTH_M",
                 "MEMORY_SAMPLE_SECONDS"):
        value = globals()[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not (math.isfinite(value) and value > 0):
            raise ValueError(f"{name} must be a positive finite number, got {value!r}.")
    # Chunk size and keyword settings: positive integers
    for name in ("REVIEW_CHUNK_SIZE", "MIN_DF", "TOP_KEYWORDS", "MATCH_BATCH_SIZE", "TOP_ZIPS", "MAP_ZIP_LABELS"):
        value = globals()[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    # Evidence radii: positive and covered by the Strategy A links
    numbers = all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in EVIDENCE_RADII_M)
    if not (EVIDENCE_RADII_M and numbers and all(0 < value <= RADIUS_M for value in EVIDENCE_RADII_M)):
        raise ValueError(f"EVIDENCE_RADII_M must be positive values up to RADIUS_M ({RADIUS_M}).")
    # Tie tolerance: a finite number of at least 0
    tolerance = SIMILARITY_TIE_TOLERANCE
    numeric = isinstance(tolerance, (int, float)) and not isinstance(tolerance, bool)
    if not (numeric and math.isfinite(tolerance) and tolerance >= 0):
        raise ValueError(f"SIMILARITY_TIE_TOLERANCE must be a finite number >= 0, got {tolerance!r}.")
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
    - Check the run parameters, then read the column names, the fixed complaint labels, the missing-value rules
      and the heatmap complaint types; each file is validated (the heatmap types against the cleaned types later).

    Input arguments:
        None.

    Return:
        dict: {"names", "labels", "missing_rules", "heatmap_types"}.
    """
    check_parameters()
    names = load_column_names(COLUMN_NAMES)
    # Column lists for the rule check
    schemas = {dataset: list(mapping.values()) for dataset, mapping in names.items()}
    # Read and check the fixed labels and the missing-value rules
    return {"names": names, "labels": load_fixed_labels(COMPLAINT_LABELS, LABEL_SIMILARITY_THRESHOLD),
            "missing_rules": load_missing_rules(MISSING_VALUE_RULES, schemas),
            "heatmap_types": load_heatmap_types(HEATMAP_TYPES)}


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
    - Names, exact copies, types, complaint types, location, same-day repeats, missing values, then the removal of
      requests that are not complaints.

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
    # Information requests and "service not needed" are not complaints
    requests = log_step(log, table, "remove non-complaints", requests,
                        remove_non_complaints(requests, NON_COMPLAINT_SERVICE_NAMES, NON_COMPLAINT_SERVICE_TYPES))
    return requests, reference


# Function to clean the Yelp businesses
def clean_businesses(config, log, reports, reference):
    """
    Description:
    - Names, study-area scope, location, removal of businesses outside Philadelphia (more than
      OUTSIDE_PHILADELPHIA_M from every valid 311 point), duplicate listings, missing values.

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
    # Remove the flagged businesses and the flag column
    business = log_step(log, table, "remove points outside Philadelphia", business,
                        remove_outside_philadelphia(business))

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
    check_references(reviews["business_id"], business["business_id"], "reviews_clean", "business_id")
    # Save the cleaned requests and reviews
    save_parquet(requests, processed / "requests_clean.parquet")
    save_parquet(reviews, processed / "reviews_clean.parquet")
    print("Wrote time_coverage.csv, location_checks.csv, missing_values.csv, complaint_labels.csv")
    return requests, business, reviews


# Function to run the complaint-text stage
def run_complaint_text(requests, log, tables):
    """
    Description:
    - Summarize the complaint-type labels, used as description proxies, as whole-label n-grams; the table itself
      is unchanged.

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
    check_references(keywords["business_id"], business["business_id"], "review_keywords", "business_id")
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
    stored = enriched.assign(**{column: to_json_text(enriched[column], column) for column in ("attributes", "hours")
                                if column in enriched.columns})
    # Save the enriched businesses and the Phase 2 step counts
    save_parquet(stored, processed / "businesses_enriched.parquet")
    write_table(pd.DataFrame(log), tables / "step_counts.csv")
    # Report the label and group counts
    groups = {group for business_groups in enriched["category_groups"] for group in business_groups}
    print(f"Category labels: {count_category_labels(business):,} -> {count_category_labels(enriched):,}; "
          f"{len(groups)} groups")
    print("Wrote businesses_enriched.parquet, step_counts.csv")
    return enriched


# Function to load the Phase 3 inputs
def run_integration_shared(processed):
    """
    Description:
    - Load the cleaned requests and the enriched businesses saved by Phase 2.

    Input arguments:
        processed (Path): Processed data folder.

    Return:
        tuple: (requests, businesses).
    """
    return (load_parquet(processed / "requests_clean.parquet"),
            load_parquet(processed / "businesses_enriched.parquet"))


# Function to run Strategy A
def run_strategy_a(requests, businesses, log, processed):
    """
    Description:
    - Link every complaint to every business within RADIUS_M and save the links.

    Input arguments:
        requests (pandas.DataFrame): Cleaned 311 requests.
        businesses (pandas.DataFrame): Enriched businesses.
        log (list): Phase 3 step counts; one row is appended.
        processed (Path): Processed data folder.

    Return:
        pandas.DataFrame: Strategy A links (raises ValueError if a key is repeated or unknown).
    """
    # Link every complaint to every business within the radius
    links = match_within(requests, businesses, RADIUS_M, MATCH_BATCH_SIZE)
    log_step(log, "strategy_a_links", "strategy A: businesses within radius", requests, links)
    # Check the keys and references before saving
    check_unique_key(links, ["service_request_id", "business_id"], "strategy_a_links")
    check_references(links["service_request_id"], requests["service_request_id"], "strategy_a_links",
                     "service_request_id")
    check_references(links["business_id"], businesses["business_id"], "strategy_a_links", "business_id")
    save_parquet(links, processed / "strategy_a_links.parquet")
    print(f"Wrote strategy_a_links.parquet: {len(links):,} links, "
          f"{links['service_request_id'].nunique():,} complaints matched")
    return links


# Function to run Strategy B
def run_strategy_b(requests, businesses, log, processed):
    """
    Description:
    - Fit the TF-IDF vectorizer on the complaint types and category labels, match each type to its best labels and
      save the mapping.

    Input arguments:
        requests (pandas.DataFrame): Cleaned 311 requests.
        businesses (pandas.DataFrame): Enriched businesses.
        log (list): Phase 3 step counts; one row is appended.
        processed (Path): Processed data folder.

    Return:
        tuple: (fitted vectorizer, mapping) (raises ValueError if a key is repeated or a type is unknown).
    """
    # Distinct complaint types and category labels, in order of first appearance
    types = list(pd.unique(requests["service_type"]))
    labels = list(dict.fromkeys(label for value in businesses["categories"] for label in category_labels(value)))
    # Fit TF-IDF once, then keep the best positive labels of each type
    vectorizer = fit_label_vectorizer(types, labels)
    mapping = match_types(vectorizer, types, labels, SIMILARITY_TIE_TOLERANCE)
    log_step(log, "strategy_b_mapping", "strategy B: complaint types to category labels", (len(types), 1), mapping)
    # Check the keys and types before saving
    check_unique_key(mapping, ["service_type", "category_label"], "strategy_b_mapping")
    check_references(mapping["service_type"], requests["service_type"], "strategy_b_mapping", "service_type")
    save_parquet(mapping, processed / "strategy_b_mapping.parquet")
    print(f"Wrote strategy_b_mapping.parquet: {mapping['service_type'].nunique()} of {len(types)} types matched")
    return vectorizer, mapping


# Function to run Strategy C
def run_strategy_c(a_links, requests, businesses, vectorizer, log, processed):
    """
    Description:
    - Rank the Strategy A candidates of each complaint by category similarity and save the ranked links.

    Input arguments:
        a_links (pandas.DataFrame): Strategy A links.
        requests (pandas.DataFrame): Cleaned 311 requests.
        businesses (pandas.DataFrame): Enriched businesses.
        vectorizer (TfidfVectorizer): The fitted Strategy B vectorizer.
        log (list): Phase 3 step counts; one row is appended.
        processed (Path): Processed data folder.

    Return:
        pandas.DataFrame: Strategy C links (raises ValueError if a key, reference, score or rank is invalid).
    """
    # Score and rank the Strategy A candidates by category similarity
    links = rank_candidates(a_links, requests, businesses, vectorizer)
    log_step(log, "strategy_c_links", "strategy C: nearby businesses ranked by similarity", a_links, links)
    # Check the keys, references, scores, ranks and Strategy A pairs before saving
    check_unique_key(links, ["service_request_id", "business_id"], "strategy_c_links")
    check_unique_key(links, ["service_request_id", "candidate_rank"], "strategy_c_links")
    check_references(links["service_request_id"], requests["service_request_id"], "strategy_c_links",
                     "service_request_id")
    check_references(links["business_id"], businesses["business_id"], "strategy_c_links", "business_id")
    check_candidates(links, a_links)
    save_parquet(links, processed / "strategy_c_links.parquet")
    print(f"Wrote strategy_c_links.parquet: {len(links):,} links, "
          f"{links['service_request_id'].nunique():,} complaints matched")
    return links


# Function to check the Strategy C links against Strategy A
def check_candidates(links, a_links):
    """
    Description:
    - Every link is a Strategy A pair with a positive score, and the ranks of each complaint are exactly 1, 2, ..., n.

    Input arguments:
        links (pandas.DataFrame): Strategy C links.
        a_links (pandas.DataFrame): Strategy A links.

    Return:
        None (raises ValueError otherwise).
    """
    keys = ["service_request_id", "business_id"]
    # Each link must be a Strategy A pair
    in_a = pd.MultiIndex.from_frame(links[keys]).isin(pd.MultiIndex.from_frame(a_links[keys]))
    # Sorted ranks of each complaint must equal 1, 2, ..., n
    ordered = links.sort_values(["service_request_id", "candidate_rank"], kind="stable")
    expected = ordered.groupby("service_request_id").cumcount().to_numpy() + 1
    consecutive = bool((ordered["candidate_rank"].to_numpy() == expected).all())
    if not (in_a.all() and (links["cosine"] > 0).all() and consecutive):
        raise ValueError("strategy_c_links: links must be Strategy A pairs with a positive score and ranks 1..n.")


# Function to replace the Phase 3 rows of the step counts
def update_step_counts(path, rows):
    """
    Description:
    - Keep the existing rows of other phases in their order, drop earlier Phase 3 rows and append the new ones.

    Input arguments:
        path (Path): step_counts.csv written by Phase 2.
        rows (list): Phase 3 step-count rows.

    Return:
        None.
    """
    # Keep the other phases' rows, then append the new Phase 3 rows
    counts = pd.read_csv(path)
    kept = counts[~counts["table"].isin(PHASE3_TABLES)]
    write_table(pd.concat([kept, pd.DataFrame(rows, columns=STEP_COUNT_COLUMNS)], ignore_index=True), path)


# Function to write the Phase 3 results
def run_integration_results(requests, businesses, a_links, b_mapping, c_links, log, processed, tables):
    """
    Description:
    - Write the radius evidence, the integrated complaints and the strategy comparison; add the Phase 3 rows to
      step_counts.csv.

    Input arguments:
        requests (pandas.DataFrame): Cleaned 311 requests.
        businesses (pandas.DataFrame): Enriched businesses.
        a_links (pandas.DataFrame): Strategy A links.
        b_mapping (pandas.DataFrame): Strategy B mapping.
        c_links (pandas.DataFrame): Strategy C links.
        log (list): Phase 3 step counts; two rows are appended.
        processed (Path): Processed data folder.
        tables (Path): Result table folder.

    Return:
        None (raises ValueError if the integrated table does not hold every complaint once, in order, or a flag
            differs from its count).
    """
    # Same-address distances and Strategy A coverage per radius
    evidence, totals = radius_evidence(requests, businesses, a_links, EVIDENCE_RADII_M)
    log_step(log, "radius_evidence", "radius evidence", a_links, evidence)
    write_table(evidence, tables / "radius_evidence.csv")
    print(f"Radius evidence: {totals['pairs']:,} same-address pairs on {totals['addresses']:,} addresses")

    # Add the match flags and counts of each strategy to every complaint
    integrated = integrate_complaints(requests, a_links, b_mapping, c_links)
    log_step(log, "complaints_integrated", "integrate complaints", requests, integrated)
    # Every cleaned complaint once, in order, with each flag equal to count > 0
    check_unique_key(integrated, ["service_request_id"], "complaints_integrated")
    counts = {"a": "a_business_count", "b": "b_label_count", "c": "c_candidate_count"}
    flags_match = all((integrated[f"is_matched_{name}"] == (integrated[count] > 0)).all()
                      for name, count in counts.items())
    if not (integrated["service_request_id"].equals(requests["service_request_id"]) and flags_match):
        raise ValueError("complaints_integrated: complaints changed or reordered, or flags differ from counts.")
    save_parquet(integrated, processed / "complaints_integrated.parquet")
    write_table(compare_strategies(integrated, a_links, b_mapping, c_links, RADIUS_M),
                tables / "strategy_comparison.csv")
    update_step_counts(tables / "step_counts.csv", log)
    print("Wrote radius_evidence.csv, complaints_integrated.parquet, strategy_comparison.csv, step_counts.csv")


# Function to run Phase 4 (analysis)
def run_analysis(processed, tables, plots):
    """
    Description:
    - ZIP hotspots (table, bar chart, hexbin map) and business vs complaint count by ZIP code (Spearman, scatter)
      use the ZIP codes found in both cleaned tables.
    - Business density vs complaint frequency in equal-area hexagonal cells (Spearman, scatter) uses all cleaned
      complaints and businesses: the unit is the cell, not the ZIP code.
    - Complaint-type shares near the category groups (table, heatmap) use all cleaned complaints and businesses:
      nearness comes from the 200 m Strategy A links, not from ZIP codes.

    Input arguments:
        processed (Path): Processed data folder.
        tables (Path): Result table folder.
        plots (Path): Result plot folder.

    Return:
        None (raises ValueError if a heatmap type is not a cleaned complaint type).
    """
    # Load the integrated complaints, enriched businesses and Strategy A links
    complaints = load_parquet(processed / "complaints_integrated.parquet")
    businesses = load_parquet(processed / "businesses_enriched.parquet")
    a_links = load_parquet(processed / "strategy_a_links.parquet")
    # Check the heatmap types against the cleaned types before any write
    heatmap_types = load_heatmap_types(HEATMAP_TYPES, complaints["service_type"])
    # ZIP analyses: complaints and businesses in the shared ZIP codes
    zips = shared_zips(complaints, businesses)
    shared_zip_complaints = complaints[complaints["zip_code"].isin(zips)]
    print(f"Shared ZIP codes: {len(zips)}, {len(shared_zip_complaints):,} complaints, "
          f"{int(businesses['zip_code'].isin(zips).sum()):,} businesses")

    # Hotspots: counts per ZIP code, top ZIP codes and the hexbin map
    counts = zip_counts(complaints, businesses)
    write_table(counts, tables / "zip_counts.csv")
    save_plot(plot_zip_hotspots(counts, TOP_ZIPS), plots / "zip_hotspots.png")
    hexbin, cells = plot_complaint_hexbin(shared_zip_complaints, HEXBIN_WIDTH_M, MAP_ZIP_LABELS)
    save_plot(hexbin, plots / "complaint_hexbin.png")
    print(f"Hexbin: {len(cells):,} cells, {int(cells.sum()):,} complaints, median {np.median(cells):.0f}, "
          f"max {int(cells.max())}")

    # Business count vs complaint count by ZIP code
    correlation = zip_correlation(counts)
    write_table(correlation, tables / "zip_correlation.csv")
    save_plot(plot_zip_correlation(counts, correlation), plots / "zip_correlation.png")
    print(f"Spearman rho {correlation['rho'].iloc[0]:.2f}, nominal p {correlation['p_value_nominal'].iloc[0]:.3f}, "
          f"n {correlation['zip_count'].iloc[0]}")

    # Business density vs complaint frequency in equal-area cells, on all cleaned complaints and businesses
    density_cells = cell_counts(complaints, businesses, HEXBIN_WIDTH_M)
    density = density_correlation(density_cells, HEXBIN_WIDTH_M)
    write_table(density, tables / "density_correlation.csv")
    save_plot(plot_density_correlation(density_cells, density), plots / "density_correlation.png")
    print(f"Density cells: {len(density_cells):,} ({density['complaint_only_cells'].iloc[0]:,} without a Yelp listing, "
          f"{density['business_only_cells'].iloc[0]:,} without a complaint), "
          f"Spearman rho {density['rho'].iloc[0]:.2f}, nominal p {density['p_value_nominal'].iloc[0]:.1e}")

    # Complaint-type shares near the category groups, on all cleaned complaints and businesses
    shares = group_type_shares(complaints, businesses, a_links)
    write_table(shares, tables / "group_type_shares.csv")
    row_order = heatmap_row_order(complaints, businesses, a_links, heatmap_types)
    save_plot(plot_group_type_shares(shares, row_order, RADIUS_M), plots / "group_type_shares.png")
    print("Wrote zip_counts.csv, zip_correlation.csv, density_correlation.csv, group_type_shares.csv and the 5 plots")


# Function to read the starting phase from the command line
def parse_start(argv=None):
    """
    Description:
    - --from N runs phase N and every later phase; without it, all phases run.

    Input arguments:
        argv (list[str]): Command-line arguments, e.g. ["--from", "3"]; None reads sys.argv.

    Return:
        int: the starting phase (exits with an error message for any other value).
    """
    parser = argparse.ArgumentParser(description="Run the pipeline from the given phase.")
    parser.add_argument("--from", dest="start", type=int, default=1, choices=PHASES,
                        help="first phase to run (default 1: all phases)")
    return parser.parse_args(argv).start


# Function to check the inputs of the starting phase
def check_prerequisites(start):
    """
    Description:
    - Phases 1 and 2 need the raw files; Phase 3 needs the cleaned requests, the enriched businesses and a
      readable step_counts.csv with rows of every Phase 2 table and no repeated step; Phase 4 needs the integrated
      complaints, the enriched businesses and the Strategy A links. Every run also needs the heatmap types, read
      by load_config. Nothing is written.

    Input arguments:
        start (int): Starting phase.

    Return:
        None (raises FileNotFoundError or ValueError naming the phase to rerun).
    """
    # Raw files and folders for a run from Phase 1 or 2
    if start <= 2:
        check_layout(RAW, PROCESSED, [FILE_311, *YELP_FILES.values()])
        return
    # Phase 3 outputs for a run from Phase 4
    if start == 4:
        missing = [name for name in ("complaints_integrated.parquet", "businesses_enriched.parquet",
                                     "strategy_a_links.parquet") if not (PROCESSED / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Phase 3 outputs missing {missing}: run python run.py --from 3 first.")
        return
    # Phase 2 outputs for a run from Phase 3
    missing = [path.name for path in (PROCESSED / "requests_clean.parquet", PROCESSED / "businesses_enriched.parquet",
                                      TABLES / "step_counts.csv") if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Phase 2 outputs missing {missing}: run python run.py --from 2 first.")
    try:
        counts = pd.read_csv(TABLES / "step_counts.csv")
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as error:
        raise ValueError("step_counts.csv is unreadable: run python run.py --from 2 first.") from error
    # The six columns, rows of every Phase 2 table and no repeated step
    complete = (list(counts.columns) == STEP_COUNT_COLUMNS and set(PHASE2_TABLES) <= set(counts["table"])
                and not counts.duplicated(["table", "step"]).any())
    if not complete:
        raise ValueError("step_counts.csv lacks the Phase 2 rows: run python run.py --from 2 first.")


# Function to run the pipeline
def main(argv=None):
    """
    Description:
    - Read the starting phase, validate the configuration and the inputs of that phase, run it and every later
      phase, and print the step counts and the runtime and peak memory of each stage.
    - A full run (no --from, or --from 1) also writes runtime.csv; a partial run leaves it as it was.

    Input arguments:
        argv (list[str]): Command-line arguments; None reads sys.argv.

    Return:
        None.
    """
    start = parse_start(argv)
    # Check the parameters, configuration files and phase inputs before any write
    config = load_config()
    check_prerequisites(start)
    runtime, log, phase3_log = [], [], []
    if start <= 1:
        # Phase 1: acquisition
        run_timed("acquisition", runtime, MEMORY_SAMPLE_SECONDS, run_acquisition, RAW, PROCESSED, TABLES, FILE_311,
                  YELP_FILES)
    if start <= 2:
        # Phase 2: cleaning, then the three enrichment stages
        requests, business, reviews = run_timed("loading_and_cleaning", runtime, MEMORY_SAMPLE_SECONDS,
                                                run_loading_and_cleaning, config, log, PROCESSED, TABLES)
        run_timed("complaint_text", runtime, MEMORY_SAMPLE_SECONDS, run_complaint_text, requests, log, TABLES)
        run_timed("review_text", runtime, MEMORY_SAMPLE_SECONDS, run_review_text, reviews, business, log,
                  PROCESSED)
        # Release the reviews once the keywords are saved
        del reviews
        run_timed("business_categories", runtime, MEMORY_SAMPLE_SECONDS, run_business_categories, business, log,
                  PROCESSED, TABLES)
        # Release the Phase 2 tables; Phase 3 reads the saved files
        del requests, business
    if start <= 3:
        # Phase 3: integration
        requests, businesses = run_timed("integration_shared", runtime, MEMORY_SAMPLE_SECONDS,
                                         run_integration_shared, PROCESSED)
        a_links = run_timed("strategy_a", runtime, MEMORY_SAMPLE_SECONDS, run_strategy_a, requests, businesses,
                            phase3_log, PROCESSED)
        vectorizer, b_mapping = run_timed("strategy_b", runtime, MEMORY_SAMPLE_SECONDS, run_strategy_b, requests,
                                          businesses, phase3_log, PROCESSED)
        c_links = run_timed("strategy_c", runtime, MEMORY_SAMPLE_SECONDS, run_strategy_c, a_links, requests,
                            businesses, vectorizer, phase3_log, PROCESSED)
        run_timed("integration_results", runtime, MEMORY_SAMPLE_SECONDS, run_integration_results, requests,
                  businesses, a_links, b_mapping, c_links, phase3_log, PROCESSED, TABLES)
        # Release the Phase 3 tables; Phase 4 reads the saved files
        del requests, businesses, a_links, vectorizer, b_mapping, c_links
    # Phase 4: analysis
    run_timed("analysis", runtime, MEMORY_SAMPLE_SECONDS, run_analysis, PROCESSED, TABLES, PLOTS)
    # Runtime and peak memory of every stage, written by a full run only
    if start == 1:
        write_table(pd.DataFrame(runtime), TABLES / "runtime.csv")
    # Print the step counts, runtimes and peak memory
    if log or phase3_log:
        print(pd.DataFrame(log + phase3_log, columns=STEP_COUNT_COLUMNS).to_string(index=False))
    for row in runtime:
        print(f"{row['stage']}: {row['runtime_seconds']} s, peak memory {row['peak_memory_mb']} MB")


if __name__ == "__main__":
    main()
