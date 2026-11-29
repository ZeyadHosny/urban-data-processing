"""Unit tests for acquisition.acquisition."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from pipeline.acquisition import (EXPECTED_311_COLUMNS, check_layout, compare_311_columns, compare_311_yelp,
                                  inventory, scan_json_lines)

# Expected pairs, written out independently of FIELD_PAIRS: (aspect, 311 columns, Yelp file, Yelp fields).
EXPECTED_PAIRS = [
    ("record identifier", "service_request_id", "business", "business_id"),
    ("record identifier", "service_request_id", "review", "review_id"),
    ("latitude", "lat", "business", "latitude"),
    ("longitude", "lon", "business", "longitude"),
    ("ZIP code", "zipcode", "business", "postal_code"),
    ("street address", "address", "business", "address"),
    ("city and state", "(none)", "business", "city, state"),
    ("category", "service_name, service_type", "business", "categories"),
    ("text fields", "subject, status_notes", "review", "text"),
    ("timestamp", "requested_datetime, updated_datetime, expected_datetime, closed_datetime", "review", "date"),
    ("link between files", "(none)", "review", "business_id"),
]
COLUMNS_311 = EXPECTED_311_COLUMNS + ["service_type"]


# Function to write a text file
def write_file(folder, name, text):
    """
    Description:
    - Write UTF-8 text to a file in the folder.

    Input arguments:
        folder (str or Path): Target folder.
        name (str): File name, e.g. "data.json".
        text (str): File content.

    Return:
        Path: the written file.
    """
    path = Path(folder) / name
    path.write_text(text, encoding="utf-8")
    return path


# Function to build scans that contain every Yelp field of EXPECTED_PAIRS
def fake_scans():
    """
    Description:
    - Business and review scans with every paired field; latitude is a number, categories null or string.

    Input arguments:
        None.

    Return:
        dict: {"business": {"field_types": ...}, "review": {"field_types": ...}}.
    """
    scans = {"business": {"field_types": {}}, "review": {"field_types": {}}}
    for _, _, yelp_file, fields in EXPECTED_PAIRS:
        for field in fields.split(", "):
            scans[yelp_file]["field_types"][field] = ["string"]
    scans["business"]["field_types"]["latitude"] = ["number"]
    scans["business"]["field_types"]["categories"] = ["null", "string"]
    return scans


class TestCheckLayout(unittest.TestCase):
    """Separate raw and processed folders and present raw files."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        self.raw, self.processed = self.root / "raw", self.root / "processed"
        self.raw.mkdir()
        self.processed.mkdir()
        write_file(self.raw, "file.csv", "x\n1\n")

    def tearDown(self):
        self.folder.cleanup()

    def test_valid_layout_accepted(self):
        """Separate folders and an existing raw file -> no error."""
        check_layout(self.raw, self.processed, [self.raw / "file.csv"])

    def test_missing_raw_file_rejected(self):
        """Raw file absent -> FileNotFoundError."""
        with self.assertRaisesRegex(FileNotFoundError, "Raw file not found"):
            check_layout(self.raw, self.processed, [self.raw / "missing.csv"])

    def test_missing_folder_rejected(self):
        """Raw or processed folder absent -> FileNotFoundError."""
        for raw, processed in [(self.root / "no_raw", self.processed), (self.raw, self.root / "no_processed")]:
            with self.assertRaisesRegex(FileNotFoundError, "Folder not found"):
                check_layout(raw, processed, [])

    def test_overlapping_folders_rejected(self):
        """Same folder, processed inside raw, or raw inside processed -> ValueError."""
        (self.raw / "processed").mkdir()
        (self.processed / "raw").mkdir()
        for raw, processed in [(self.raw, self.raw), (self.raw, self.raw / "processed"),
                               (self.processed / "raw", self.processed)]:
            with self.assertRaisesRegex(ValueError, "separate folders"):
                check_layout(raw, processed, [])

    def test_file_outside_raw_rejected(self):
        """Raw file outside the raw folder -> ValueError."""
        outside = write_file(self.root, "outside.csv", "x\n")
        with self.assertRaisesRegex(ValueError, "not inside"):
            check_layout(self.raw, self.processed, [outside])


class TestScanJsonLines(unittest.TestCase):
    """Records, blank lines, field types and errors of a JSON-lines scan."""

    def test_counts_records_blank_lines_types_and_presence(self):
        """3 records and 2 blank lines -> counts, sorted types per field and records per field."""
        text = '{"a": 1, "b": true, "s": "x"}\n\n   \n{"a": null, "c": [1]}\n{"a": 2.5, "b": {"k": "v"}}\n'
        with tempfile.TemporaryDirectory() as folder:
            scan = scan_json_lines(write_file(folder, "data.json", text))
        self.assertEqual((scan["records"], scan["blank_lines"]), (3, 2))
        self.assertEqual(scan["field_types"], {"a": ["integer", "null", "number"], "b": ["boolean", "object"],
                                               "s": ["string"], "c": ["array"]})
        self.assertEqual(scan["field_present"], {"a": 3, "b": 2, "s": 1, "c": 1})

    def test_non_ascii_and_last_line_without_newline(self):
        """Non-ASCII text, no final newline -> both records read."""
        with tempfile.TemporaryDirectory() as folder:
            scan = scan_json_lines(write_file(folder, "data.json", '{"name": "Café"}\n{"name": "Ñandú"}'))
        self.assertEqual((scan["records"], scan["field_types"]), (2, {"name": ["string"]}))

    def test_empty_file(self):
        """Empty file -> zero records and no fields."""
        with tempfile.TemporaryDirectory() as folder:
            scan = scan_json_lines(write_file(folder, "empty.json", ""))
        self.assertEqual(scan, {"records": 0, "blank_lines": 0, "field_types": {}, "field_present": {}})

    def test_invalid_lines_name_file_and_line(self):
        """Invalid JSON or a non-object record on line 2 -> ValueError naming the file and line."""
        for text, message in [('{"a": 1}\n{oops\n', "not valid JSON"), ('{"a": 1}\n[1, 2]\n', "not a JSON object")]:
            with tempfile.TemporaryDirectory() as folder:
                with self.assertRaisesRegex(ValueError, rf"bad\.json, line 2: .*{message}"):
                    scan_json_lines(write_file(folder, "bad.json", text))


class TestInventory(unittest.TestCase):
    """One inventory row per data file."""

    def test_rows_for_csv_and_json_files(self):
        """311 CSV, complete, partial and empty JSON files -> sizes, counts, fields and presence flags."""
        padding = "x" * 100_000
        with tempfile.TemporaryDirectory() as folder:
            file_311 = write_file(folder, "311.csv", "objectid,address\n1,Café Street\n2,Main Street\n")
            files = {
                "complete": write_file(folder, "complete.json", f'{{"id": "x", "n": 1, "pad": "{padding}"}}\n\n'
                                                                f'{{"id": "y", "n": 2, "pad": "{padding}"}}\n'),
                "partial": write_file(folder, "partial.json", '{"id": "x", "n": 1}\n{"id": "y"}\n'),
                "empty": write_file(folder, "empty.json", ""),
            }
            scans = {name: scan_json_lines(path) for name, path in files.items()}
            raw_311 = pd.read_csv(file_311, dtype=str, keep_default_na=False)
            table = inventory(file_311, raw_311, files, scans).set_index("dataset")
        self.assertEqual(list(table.index), ["Philadelphia 311 (2025)", "Yelp complete", "Yelp partial",
                                             "Yelp empty"])
        row_311 = table.loc["Philadelphia 311 (2025)"]
        self.assertEqual((row_311["file"], row_311["format"], row_311["records"], row_311["n_fields"],
                          row_311["fields"]), ("311.csv", "CSV", 2, 2, "objectid, address"))
        self.assertTrue(pd.isna(row_311["blank_lines"]) and pd.isna(row_311["fields_in_every_record"]))
        complete = table.loc["Yelp complete"]
        self.assertEqual((complete["format"], complete["records"], complete["blank_lines"], complete["n_fields"],
                          complete["size_mb"]), ("JSON lines", 2, 1, 3, 0.2))
        self.assertEqual(complete["fields"], "id (string), n (integer), pad (string)")
        self.assertEqual([table.loc["Yelp complete", "fields_in_every_record"],
                          table.loc["Yelp partial", "fields_in_every_record"]], [True, False])
        self.assertEqual((table.loc["Yelp empty", "records"], table.loc["Yelp empty", "n_fields"]), (0, 0))
        self.assertTrue(pd.isna(table.loc["Yelp empty", "fields_in_every_record"]))


class TestCompare311Columns(unittest.TestCase):
    """Expected versus actual 311 columns, ignoring order."""

    def test_exact_column_list(self):
        """Output columns -> column, in_expected, in_actual, difference."""
        self.assertEqual(list(compare_311_columns(EXPECTED_311_COLUMNS).columns),
                         ["column", "in_expected", "in_actual", "difference"])

    def test_reversed_order_is_as_expected(self):
        """Expected columns in reverse order -> 18 rows, all "as expected", in documented order."""
        table = compare_311_columns(EXPECTED_311_COLUMNS[::-1])
        self.assertEqual(list(table["column"]), EXPECTED_311_COLUMNS)
        self.assertEqual(set(table["difference"]), {"as expected"})

    def test_missing_and_extra_columns(self):
        """media_url missing, extras z_extra then a_extra -> expected order, then extras in file order."""
        actual = ["z_extra"] + [name for name in EXPECTED_311_COLUMNS if name != "media_url"] + ["a_extra"]
        table = compare_311_columns(actual).set_index("column")
        self.assertEqual(list(table.index), EXPECTED_311_COLUMNS + ["z_extra", "a_extra"])
        self.assertEqual(table.loc["media_url"].tolist(), [True, False, "missing from file"])
        self.assertEqual(table.loc["z_extra"].tolist(), [False, True, "extra column"])
        self.assertEqual(table.loc["a_extra"].tolist(), [False, True, "extra column"])
        self.assertEqual(table.loc["objectid", "difference"], "as expected")

    def test_case_and_spaces_do_not_match(self):
        """"ObjectID" and " lat" -> objectid and lat missing, both variants extra."""
        actual = ["ObjectID", " lat"] + [name for name in EXPECTED_311_COLUMNS if name not in ("objectid", "lat")]
        table = compare_311_columns(actual).set_index("column")
        self.assertEqual((table.loc["objectid", "difference"], table.loc["lat", "difference"]),
                         ("missing from file", "missing from file"))
        self.assertEqual((table.loc["ObjectID", "difference"], table.loc[" lat", "difference"]),
                         ("extra column", "extra column"))


class TestCompare311Yelp(unittest.TestCase):
    """Corresponding 311 and Yelp fields."""

    def test_matches_expected_pairs(self):
        """All fields present -> the 11 expected pairs with their JSON types."""
        table = compare_311_yelp(COLUMNS_311, fake_scans())
        pairs = list(table[["aspect", "fields_311", "yelp_file", "fields_yelp"]].itertuples(index=False, name=None))
        self.assertEqual(pairs, EXPECTED_PAIRS)
        self.assertEqual(table.loc[table["aspect"] == "latitude", "yelp_json_types"].item(), "latitude: number")
        self.assertEqual(table.loc[table["aspect"] == "category", "yelp_json_types"].item(),
                         "categories: null/string")
        self.assertTrue(table["correspondence"].str.len().gt(0).all())

    def test_missing_311_column_rejected(self):
        """Only objectid in the 311 file -> ValueError naming the 311 file."""
        with self.assertRaisesRegex(ValueError, "311 file"):
            compare_311_yelp(["objectid"], fake_scans())

    def test_missing_yelp_field_rejected(self):
        """latitude absent from the business scan -> ValueError naming Yelp business."""
        scans = fake_scans()
        del scans["business"]["field_types"]["latitude"]
        with self.assertRaisesRegex(ValueError, "Yelp business"):
            compare_311_yelp(COLUMNS_311, scans)


if __name__ == "__main__":
    unittest.main()
