"""
Description:
- Raw data layout check, file inventory and schema comparisons of the 311 and Yelp files.
"""

import json
from pathlib import Path

import pandas as pd

EXPECTED_311_COLUMNS = [
    "objectid", "service_request_id", "subject", "status", "status_notes", "service_name", "service_code",
    "agency_responsible", "service_notice", "requested_datetime", "updated_datetime", "expected_datetime",
    "closed_datetime", "address", "zipcode", "media_url", "lat", "lon",
]

JSON_TYPE = {str: "string", int: "integer", float: "number", bool: "boolean", dict: "object", list: "array",
             type(None): "null"}

# Corresponding fields: (aspect, 311 columns, Yelp file, Yelp fields, correspondence).
FIELD_PAIRS = [
    ("record identifier", ["service_request_id"], "business", ["business_id"],
     "analogous role: identifies a 311 request vs a Yelp business; not a shared key"),
    ("record identifier", ["service_request_id"], "review", ["review_id"],
     "analogous role: identifies a 311 request vs a Yelp review; not a shared key"),
    ("latitude", ["lat"], "business", ["latitude"], "same kind of value"),
    ("longitude", ["lon"], "business", ["longitude"], "same kind of value"),
    ("ZIP code", ["zipcode"], "business", ["postal_code"], "same kind of value"),
    ("street address", ["address"], "business", ["address"], "same kind of value"),
    ("city and state", [], "business", ["city", "state"], "Yelp only"),
    ("category", ["service_name", "service_type"], "business", ["categories"],
     "analogous role: 311 request type vs Yelp business categories"),
    ("text fields", ["subject", "status_notes"], "review", ["text"],
     "311 subject/status notes vs Yelp narrative review text; not equivalent descriptions"),
    ("timestamp", ["requested_datetime", "updated_datetime", "expected_datetime", "closed_datetime"], "review",
     ["date"], "analogous role: 311 request lifecycle times vs Yelp review date"),
    ("link between files", [], "review", ["business_id"],
     "Yelp only: links each review to its business; 311 is a single table of requests"),
]


# Function to check the raw and processed data folders
def check_layout(raw, processed, files):
    """
    Description:
    - Both folders must exist and be separate (neither inside the other).
    - Every raw file must exist inside the raw folder.

    Input arguments:
        raw (str or Path): Raw data folder, e.g. data/raw.
        processed (str or Path): Processed data folder, e.g. data/processed.
        files (list[Path]): Raw files the pipeline reads.

    Return:
        None (raises FileNotFoundError for a missing folder or file; ValueError if the folders overlap or a file
            is outside the raw folder).
    """
    # Resolve both folders to absolute paths
    raw, processed = Path(raw).resolve(), Path(processed).resolve()
    # Both folders must exist
    for folder in (raw, processed):
        if not folder.is_dir():
            raise FileNotFoundError(f"Folder not found: {folder}")
    # The folders must not overlap
    if raw == processed or raw in processed.parents or processed in raw.parents:
        raise ValueError(f"Raw and processed data must be in separate folders: {raw}, {processed}")
    # Every raw file must exist inside the raw folder
    for file in files:
        file = Path(file).resolve()
        if raw not in file.parents:
            raise ValueError(f"Raw file is not inside {raw}: {file}")
        if not file.is_file():
            raise FileNotFoundError(f"Raw file not found: {file} (see README, Data).")


# Function to scan a JSON-lines file
def scan_json_lines(path):
    """
    Description:
    - Read the file line by line, one record at a time.
    - Count records and blank lines; for each top-level field, record its JSON types and how many records have it.

    Input arguments:
        path (str or Path): JSON-lines file.

    Return:
        dict: {"records", "blank_lines", "field_types" (field -> sorted type names), "field_present"
            (field -> record count)} (raises ValueError naming the file and line for invalid JSON or a record that
            is not a JSON object).
    """
    records = blank_lines = 0
    field_types = {}
    field_present = {}
    # Read the file one line at a time
    with open(path, "rb") as file:
        for line_number, line in enumerate(file, start=1):
            # Count blank lines
            if not line.strip():
                blank_lines += 1
                continue
            # Parse the line as one JSON record
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{Path(path).name}, line {line_number}: not valid JSON ({error})") from error
            # Each record must be a JSON object
            if not isinstance(record, dict):
                raise ValueError(f"{Path(path).name}, line {line_number}: record is not a JSON object")
            records += 1
            # Record the JSON types and presence of each field
            for field, value in record.items():
                field_types.setdefault(field, set()).add(JSON_TYPE[type(value)])
                field_present[field] = field_present.get(field, 0) + 1
    return {"records": records, "blank_lines": blank_lines,
            "field_types": {field: sorted(types) for field, types in field_types.items()},
            "field_present": field_present}


# Function to build the file inventory
def inventory(file_311, raw_311, yelp_files, yelp_scans):
    """
    Description:
    - One row per data file: size, format, records and fields.

    Input arguments:
        file_311 (str or Path): The 311 CSV file.
        raw_311 (pandas.DataFrame): The 311 table as read (all text).
        yelp_files (dict): Yelp file name -> path, e.g. {"business": Path(...)}.
        yelp_scans (dict): Yelp file name -> result of scan_json_lines.

    Return:
        pandas.DataFrame: columns dataset, file, format, size_mb, records, blank_lines, n_fields,
            fields_in_every_record, fields (MB = 1,000,000 bytes; blank_lines and fields_in_every_record missing
            for the CSV).
    """
    # One row for the 311 CSV
    rows = [{
        "dataset": "Philadelphia 311 (2025)", "file": Path(file_311).name, "format": "CSV",
        "size_mb": round(Path(file_311).stat().st_size / 1e6, 1), "records": len(raw_311), "blank_lines": pd.NA,
        "n_fields": raw_311.shape[1], "fields_in_every_record": pd.NA, "fields": ", ".join(raw_311.columns),
    }]
    # One row per Yelp file
    for name, path in yelp_files.items():
        scan = yelp_scans[name]
        rows.append({
            "dataset": f"Yelp {name}", "file": Path(path).name, "format": "JSON lines",
            "size_mb": round(Path(path).stat().st_size / 1e6, 1), "records": scan["records"],
            "blank_lines": scan["blank_lines"], "n_fields": len(scan["field_types"]),
            "fields_in_every_record": (all(count == scan["records"] for count in scan["field_present"].values())
                                       if scan["records"] else pd.NA),
            "fields": ", ".join(f"{field} ({'/'.join(types)})" for field, types in scan["field_types"].items()),
        })
    return pd.DataFrame(rows)


# Function to compare the expected and actual 311 columns
def compare_311_columns(actual):
    """
    Description:
    - List every column: the expected ones in their documented order, then the extra ones in file order.
    - Order is ignored; names are compared exactly as read.

    Input arguments:
        actual (list[str]): Column names of the 311 file, e.g. ["objectid", "service_request_id", ...].

    Return:
        pandas.DataFrame: columns column, in_expected, in_actual, difference
            ("as expected", "missing from file" or "extra column").
    """
    rows = []
    # Expected columns first, then extra columns in file order
    for column in EXPECTED_311_COLUMNS + [name for name in actual if name not in EXPECTED_311_COLUMNS]:
        in_expected, in_actual = column in EXPECTED_311_COLUMNS, column in actual
        # Label each column by where it was found
        difference = "as expected" if in_expected and in_actual else (
            "missing from file" if in_expected else "extra column")
        rows.append({"column": column, "in_expected": in_expected, "in_actual": in_actual, "difference": difference})
    return pd.DataFrame(rows)


# Function to compare corresponding 311 and Yelp fields
def compare_311_yelp(columns_311, yelp_scans):
    """
    Description:
    - One row per pair of corresponding fields, with the JSON types found in the Yelp file.
    - 311 values have no types in the CSV file; they are read as text.

    Input arguments:
        columns_311 (list[str]): Column names of the 311 file.
        yelp_scans (dict): Yelp file name -> result of scan_json_lines.

    Return:
        pandas.DataFrame: columns aspect, fields_311, yelp_file, fields_yelp, yelp_json_types, correspondence
            (raises ValueError if a listed 311 column or Yelp field is missing).
    """
    rows = []
    for aspect, columns, yelp_file, fields, correspondence in FIELD_PAIRS:
        # Stop if a listed 311 column is missing
        missing_311 = [column for column in columns if column not in columns_311]
        if missing_311:
            raise ValueError(f"{aspect}: columns not found in the 311 file: {missing_311}")
        # Stop if a listed Yelp field is missing
        types = yelp_scans[yelp_file]["field_types"]
        missing_yelp = [field for field in fields if field not in types]
        if missing_yelp:
            raise ValueError(f"{aspect}: fields not found in Yelp {yelp_file}: {missing_yelp}")
        # Describe the pair with the Yelp JSON types
        rows.append({
            "aspect": aspect, "fields_311": ", ".join(columns) if columns else "(none)", "yelp_file": yelp_file,
            "fields_yelp": ", ".join(fields),
            "yelp_json_types": ", ".join(f"{field}: {'/'.join(types[field])}" for field in fields),
            "correspondence": correspondence,
        })
    return pd.DataFrame(rows)
