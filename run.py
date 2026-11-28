"""
Description:
- Run the pipeline: python run.py
- Implemented so far: Phase 1 (acquisition).
"""

from pathlib import Path

import pandas as pd

from pipeline.acquisition import check_layout, compare_311_columns, compare_311_yelp, inventory, scan_json_lines
from pipeline.common import run_timed, write_table

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "results" / "tables"
FILE_311 = RAW / "Philadelphia_311_2025.csv"
YELP_FILES = {name: RAW / "yelp_dataset" / f"yelp_academic_dataset_{name}.json"
              for name in ("business", "review", "tip", "checkin", "user")}

MEMORY_SAMPLE_SECONDS = 0.1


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


# Function to run the full pipeline
def main():
    """
    Description:
    - Run every implemented phase in order and print the runtime and peak memory of each stage.
    - runtime.csv is written once all phases are implemented.

    Input arguments:
        None.

    Return:
        None.
    """
    runtime = []
    run_timed("acquisition", runtime, MEMORY_SAMPLE_SECONDS, run_acquisition, RAW, PROCESSED, TABLES, FILE_311,
              YELP_FILES)
    for row in runtime:
        print(f"{row['stage']}: {row['runtime_seconds']} s, peak memory {row['peak_memory_mb']} MB")


if __name__ == "__main__":
    main()
