"""
Description:
- Shared helpers: column names, step counts, type parsing, key checks, JSON text, file input and output, stage
  timing and memory.
"""

import json
import math
import re
import threading
from pathlib import Path
from time import perf_counter

import pandas as pd
import psutil

COLUMN_NAME_FIELDS = ("dataset", "original_name", "standard_name", "rule")
STANDARD_NAME_PATTERN = re.compile(r"[a-z0-9]+(_[a-z0-9]+)*")
BYTES_PER_MB = 1_000_000


# Function to read the column-name mapping
def load_column_names(path):
    """
    Description:
    - Read the mapping file and group it by dataset.
    - Standard names must be lowercase ASCII words joined by "_".

    Input arguments:
        path (str or Path): CSV with columns dataset, original_name, standard_name, rule.

    Return:
        dict: {dataset: {original_name: standard_name}} (raises ValueError on a missing column, a blank value,
            a duplicate original or standard name within a dataset, or an invalid standard name).
    """
    # Read every value as text
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    # Stop if a required column is missing
    missing_fields = [field for field in COLUMN_NAME_FIELDS if field not in table.columns]
    if missing_fields:
        raise ValueError(f"{path}: missing columns {missing_fields}.")

    # Check each row and group the names by dataset
    names = {}
    for line, row in enumerate(table.itertuples(index=False), start=2):
        if not all(value.strip() for value in (row.dataset, row.original_name, row.standard_name)):
            raise ValueError(f"{path}, line {line}: blank dataset, original_name or standard_name.")
        if not STANDARD_NAME_PATTERN.fullmatch(row.standard_name):
            raise ValueError(f"{path}, line {line}: invalid standard name {row.standard_name!r}.")
        dataset_names = names.setdefault(row.dataset, {})
        if row.original_name in dataset_names:
            raise ValueError(f"{path}, line {line}: {row.original_name!r} listed twice for {row.dataset}.")
        if row.standard_name in dataset_names.values():
            raise ValueError(f"{path}, line {line}: {row.standard_name!r} used twice for {row.dataset}.")
        dataset_names[row.original_name] = row.standard_name
    return names


# Function to rename the columns of a table
def standardize_column_names(df, names):
    """
    Description:
    - Rename every column as listed; values, dtypes, index and column order stay the same.

    Input arguments:
        df (pandas.DataFrame): Table as read from its source file.
        names (dict): {original_name: standard_name} for this table, from load_column_names.

    Return:
        pandas.DataFrame: renamed table (raises ValueError naming the columns if a column is duplicated,
            not listed, listed but absent, or would share its new name with another column).
    """
    columns = list(df.columns)
    targets = [names[column] for column in columns if column in names]
    # Collect every naming problem
    problems = {
        "duplicate columns": sorted({column for column in columns if columns.count(column) > 1}),
        "columns not listed": [column for column in columns if column not in names],
        "listed columns absent": [column for column in names if column not in columns],
        "duplicate new names": sorted({target for target in targets if targets.count(target) > 1}),
    }
    # Stop at the first problem found
    for problem, found in problems.items():
        if found:
            raise ValueError(f"Column names: {problem}: {found}.")
    # Rename the columns, keeping their order
    return df.set_axis([names[column] for column in columns], axis=1)


# Function to record the row and column counts of one step
def log_step(log, table, step, before, after):
    """
    Description:
    - Append one row with the counts before and after a step; steps that change nothing are logged too.

    Input arguments:
        log (list): Count rows collected so far; one dict is appended.
        table (str): Table name, e.g. "311".
        step (str): Step name, e.g. "scope filter".
        before (pandas.DataFrame or tuple): Table before the step, or its (rows, columns).
        after (pandas.DataFrame or tuple): Table after the step, or its (rows, columns).

    Return:
        pandas.DataFrame or tuple: after, unchanged.
    """
    # Read the counts from a table or a (rows, columns) pair
    rows_before, cols_before = before.shape if isinstance(before, pd.DataFrame) else before
    rows_after, cols_after = after.shape if isinstance(after, pd.DataFrame) else after
    # Append one count row
    log.append({"table": table, "step": step, "rows_before": int(rows_before), "rows_after": int(rows_after),
                "cols_before": int(cols_before), "cols_after": int(cols_after)})
    return after


# Function to find blank text values
def blank_values(values):
    """
    Description:
    - Missing, empty or space-only values.

    Input arguments:
        values (pandas.Series): Values to test.

    Return:
        pandas.Series: True where blank.
    """
    return values.isna() | values.astype(str).str.fullmatch(r"\s*")


# Function to convert text to whole numbers
def parse_integers(values, column):
    """
    Description:
    - Convert to the nullable Int64 type; blank values become missing.

    Input arguments:
        values (pandas.Series): Values as read, e.g. "1001".
        column (str): Column name, used in errors.

    Return:
        pandas.Series: Int64 values (raises ValueError naming the column if a non-blank value is not a valid Int64
            integer).
    """
    # Blank values become missing
    blank = blank_values(values)
    # Parse numbers using nullable numeric types
    numbers = pd.to_numeric(values.where(~blank), errors="coerce", dtype_backend="numpy_nullable")
    # Find non-blank values that are not whole numbers in the Int64 range
    invalid = ~blank & (numbers.isna() | (numbers % 1 != 0) | ~numbers.between(-(2 ** 63), 2 ** 63 - 1))
    # Stop with the first invalid value as an example
    if invalid.any():
        example = values[invalid].iloc[0]
        raise ValueError(f"{column}: {int(invalid.sum())} values are not valid Int64 integers, e.g. {example!r}.")
    # Return the values as nullable Int64
    return numbers.astype("Int64")


# Function to convert text to datetimes
def parse_datetimes(values, column, utc):
    """
    Description:
    - Parse ISO 8601 text; blank values become missing.

    Input arguments:
        values (pandas.Series): Values as read, e.g. "2025-01-01T05:00:00Z".
        column (str): Column name, used in errors.
        utc (bool): True for UTC datetimes, False to keep them without a time zone.

    Return:
        pandas.Series: datetimes (raises ValueError naming the column if a non-blank value cannot be parsed).
    """
    # Blank values become missing
    blank = blank_values(values)
    # Parse ISO 8601 text; unparseable values become missing
    parsed = pd.to_datetime(values.where(~blank), format="ISO8601", utc=utc, errors="coerce")
    # Find non-blank values that did not parse
    invalid = ~blank & parsed.isna()
    # Stop with the first invalid value as an example
    if invalid.any():
        raise ValueError(f"{column}: {int(invalid.sum())} values are not dates, e.g. {values[invalid].iloc[0]!r}.")
    return parsed


# Function to check that key columns identify each row
def check_unique_key(df, key_columns, table):
    """
    Description:
    - Key values must be present and unique.

    Input arguments:
        df (pandas.DataFrame): Table to check.
        key_columns (list[str]): Key columns, e.g. ["service_request_id"].
        table (str): Table name, used in errors.

    Return:
        None (raises ValueError if a key value is missing or repeated).
    """
    keys = df[key_columns]
    # Stop if a key value is missing or repeated
    if keys.isna().any().any() or keys.duplicated().any():
        raise ValueError(f"{table}: {key_columns} must be present and unique.")


# Function to check that values refer to existing keys
def check_references(values, valid, table, column):
    """
    Description:
    - Every value must be one of the valid keys.

    Input arguments:
        values (pandas.Series): Values to check, e.g. the business_id of each link.
        valid (pandas.Series): Existing keys, e.g. the business_id of the cleaned businesses.
        table (str): Table name, used in errors.
        column (str): Column name, used in errors.

    Return:
        None (raises ValueError if a value is not a valid key).
    """
    # Stop if any value has no matching key
    if not values.isin(valid).all():
        raise ValueError(f"{table}: {column} values missing from the cleaned tables.")


# Function to store nested values as JSON text
def to_json_text(values, column):
    """
    Description:
    - Convert each dict to JSON text, keys and characters as stored; missing values stay missing.

    Input arguments:
        values (pandas.Series): Values as read, e.g. {"WiFi": "u'free'"}.
        column (str): Column name, used in errors.

    Return:
        pandas.Series: JSON text or missing (raises TypeError naming the column for any other value).
    """
    # Reject values that are neither dicts nor missing
    is_dict = values.map(lambda value: isinstance(value, dict))
    if (~is_dict & values.notna()).any():
        raise TypeError(f"{column}: values must be dicts or missing.")
    # Write each dict as JSON text; missing values stay missing
    return values.map(lambda value: json.dumps(value, ensure_ascii=False) if isinstance(value, dict) else pd.NA)


# Function to save a table as Parquet
def save_parquet(df, path):
    """
    Description:
    - Write the table with pyarrow, creating the folder if needed; the index is not stored.

    Input arguments:
        df (pandas.DataFrame): Table to save.
        path (str or Path): Target file, e.g. data/processed/requests_clean.parquet.

    Return:
        None.
    """
    path = Path(path)
    # Create the folder if needed
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write with pyarrow, without the index
    df.to_parquet(path, engine="pyarrow", index=False)


# Function to read a table saved by an earlier phase
def load_parquet(path):
    """
    Description:
    - Read a Parquet file written by save_parquet.

    Input arguments:
        path (str or Path): File to read.

    Return:
        pandas.DataFrame: the saved table (raises FileNotFoundError if the file is missing; other errors unchanged).
    """
    # Suggest running the earlier phases if the file is missing
    try:
        return pd.read_parquet(path, engine="pyarrow")
    except FileNotFoundError as error:
        raise FileNotFoundError(f"{path} not found: run the earlier phases first.") from error


# Function to write a result table
def write_table(df, path):
    """
    Description:
    - Write the table as UTF-8 CSV without the index, creating the folder if needed.

    Input arguments:
        df (pandas.DataFrame): Table to write.
        path (str or Path): Target file, e.g. results/tables/step_counts.csv.

    Return:
        None.
    """
    path = Path(path)
    # Create the folder if needed
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write UTF-8 CSV without the index
    df.to_csv(path, index=False, encoding="utf-8")


# Function to save a figure
def save_plot(fig, path):
    """
    Description:
    - Save the figure, creating the folder if needed; the format follows the file extension.

    Input arguments:
        fig (matplotlib.figure.Figure): Figure to save.
        path (str or Path): Target file, e.g. results/plots/zip_hotspots.png.

    Return:
        None.
    """
    path = Path(path)
    # Create the folder if needed
    path.parent.mkdir(parents=True, exist_ok=True)
    # Save in the format given by the file extension
    fig.savefig(path)


# Function to read the memory in use by this process
def process_memory_bytes():
    """
    Description:
    - Resident set size of the current Python process.

    Input arguments:
        None.

    Return:
        int: memory in bytes.
    """
    return psutil.Process().memory_info().rss


# Function to keep the highest memory reading until stopped
def sample_peak_memory(stop, interval_s, peak):
    """
    Description:
    - Read the memory every interval_s seconds until stop is set; the wait ends as soon as stop is set.

    Input arguments:
        stop (threading.Event): Event that ends the sampling.
        interval_s (float): Seconds between readings, e.g. 0.1.
        peak (list): One-element list with the highest reading in bytes; updated in place.

    Return:
        None.
    """
    # Keep the highest reading until stopped
    while not stop.wait(interval_s):
        peak[0] = max(peak[0], process_memory_bytes())


# Function to run a stage and record its runtime and peak memory
def run_timed(stage, runtime, interval_s, function, *args, **kwargs):
    """
    Description:
    - Run function(*args, **kwargs) and measure its runtime with perf_counter.
    - Measure its peak memory from readings at the start, every interval_s seconds in a background thread,
      and at the end.
    - Append one row only if the function finishes; the sampler always stops and an error is re-raised.

    Input arguments:
        stage (str): Stage name, e.g. "acquisition".
        runtime (list): Runtime rows collected so far; one dict is appended.
        interval_s (float): Seconds between memory readings, e.g. 0.1.
        function (callable): The stage to run.
        args, kwargs: Arguments passed to function.

    Return:
        object: the result of function; appends {"stage", "runtime_seconds", "peak_memory_mb"}, MB = 1,000,000 bytes
            (raises ValueError if interval_s is not positive and finite).
    """
    # Reject an interval that is not positive and finite
    if not (interval_s > 0 and math.isfinite(interval_s)):
        raise ValueError(f"interval_s must be a positive finite number, got {interval_s}.")
    # Start from the reading before the stage
    peak = [process_memory_bytes()]
    # Start the background memory sampler
    stop = threading.Event()
    sampler = threading.Thread(target=sample_peak_memory, args=(stop, interval_s, peak), name="memory-sampler",
                               daemon=True)
    sampler.start()
    # Time the stage
    try:
        start = perf_counter()
        result = function(*args, **kwargs)
        elapsed = perf_counter() - start
    finally:
        # Always stop the sampler, also after an error
        stop.set()
        sampler.join()
    # Include the reading after the stage
    peak_bytes = max(peak[0], process_memory_bytes())
    # Record the runtime and peak memory, rounded to 1 decimal
    runtime.append({"stage": stage, "runtime_seconds": round(elapsed, 1),
                    "peak_memory_mb": round(peak_bytes / BYTES_PER_MB, 1)})
    return result
