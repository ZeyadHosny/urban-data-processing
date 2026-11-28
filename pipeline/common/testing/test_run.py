"""Unit tests for run (the pipeline entry point)."""
import tempfile
import unittest
from pathlib import Path

import run


# Function to build a small raw data layout
def make_layout(root):
    """
    Description:
    - Create raw, processed and tables folders with a two-column 311 CSV and one-record Yelp files.

    Input arguments:
        root (Path): Temporary folder.

    Return:
        tuple: (raw, processed, tables, file_311, yelp_files).
    """
    raw, processed, tables = root / "raw", root / "processed", root / "tables"
    for folder in (raw / "yelp_dataset", processed):
        folder.mkdir(parents=True)
    file_311 = raw / "311.csv"
    file_311.write_text("objectid,lat\n1,39.9\n", encoding="utf-8")
    yelp_files = {name: raw / "yelp_dataset" / f"{name}.json" for name in ("business", "review")}
    yelp_files["business"].write_text('{"business_id": "b1"}\n', encoding="utf-8")
    yelp_files["review"].write_text('{"review_id": "r1"}\n', encoding="utf-8")
    return raw, processed, tables, file_311, yelp_files


class TestRunAcquisition(unittest.TestCase):
    """Phase 1 writes its tables as soon as they are built."""

    def test_column_report_written_before_a_later_error(self):
        """Fields missing for the schema comparison -> ValueError; column report and inventory already written."""
        with tempfile.TemporaryDirectory() as folder:
            raw, processed, tables, file_311, yelp_files = make_layout(Path(folder))
            with self.assertRaises(ValueError):
                run.run_acquisition(raw, processed, tables, file_311, yelp_files)
            self.assertEqual(sorted(path.name for path in tables.iterdir()),
                             ["inventory.csv", "schema_311_columns.csv"])

    def test_column_report_written_before_the_yelp_scan(self):
        """Invalid JSON in the first Yelp file -> ValueError; only the column report written."""
        with tempfile.TemporaryDirectory() as folder:
            raw, processed, tables, file_311, yelp_files = make_layout(Path(folder))
            yelp_files["business"].write_text("{oops\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                run.run_acquisition(raw, processed, tables, file_311, yelp_files)
            self.assertEqual([path.name for path in tables.iterdir()], ["schema_311_columns.csv"])


if __name__ == "__main__":
    unittest.main()
