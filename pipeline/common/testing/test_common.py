"""Unit tests for common.common."""
import itertools
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pipeline.common import (blank_values, check_references, check_unique_key, load_column_names, load_parquet,
                             log_step, parse_datetimes, parse_integers, run_timed, save_parquet, save_plot,
                             standardize_column_names, to_json_text, write_table)

# Module of the common implementation, used only as a patch target (where its names are looked up).
COMMON_MODULE = "pipeline.common.implementation.common"
COMMITTED_NAMES = Path(__file__).resolve().parents[1] / "column_names.csv"
HEADER = ["dataset", "original_name", "standard_name", "rule"]


# Function to write a small column-name file
def write_names(folder, rows, header=HEADER):
    """
    Description:
    - Write the rows as a CSV mapping file in the folder.

    Input arguments:
        folder (str): Temporary folder.
        rows (list[tuple]): One tuple per line, e.g. ("311", "lat", "latitude", "rule").
        header (list[str]): Column names of the file.

    Return:
        Path: the written file.
    """
    path = Path(folder) / "names.csv"
    pd.DataFrame(rows, columns=header).to_csv(path, index=False)
    return path


# Function to build a small table
def sample_table():
    """
    Description:
    - Two rows with an integer, a text and a float column and a non-default index.

    Input arguments:
        None.

    Return:
        pandas.DataFrame: columns lat, zipcode, objectid; index [10, 20].
    """
    return pd.DataFrame({"lat": [39.9, 40.0], "zipcode": ["19103", "19104"], "objectid": [1, 2]}, index=[10, 20])


# Function to run an empty stage with fixed memory readings and clock values
def run_empty_stage(readings, clock=(10.0, 12.36), stage="stage"):
    """
    Description:
    - Run a stage that does nothing; the 60-second sampling interval means only the start and end readings are taken.

    Input arguments:
        readings (list[int]): Memory readings in bytes at the start and end, e.g. [150_000_000, 250_000_000].
        clock (tuple[float]): perf_counter values at start and end.
        stage (str): Stage name.

    Return:
        list[dict]: the runtime rows.
    """
    runtime = []
    with (patch(COMMON_MODULE + ".process_memory_bytes", side_effect=readings),
          patch(COMMON_MODULE + ".perf_counter", side_effect=clock)):
        run_timed(stage, runtime, 60, Mock())
    return runtime


# Function to wait until a mock has been called a number of times
def wait_for_calls(mock, count, timeout_s=5):
    """
    Description:
    - Poll the mock's call count every 0.01 s until it reaches count or the timeout ends.

    Input arguments:
        mock (unittest.mock.Mock): Mock to watch.
        count (int): Calls to wait for, e.g. 2.
        timeout_s (float): Seconds before giving up.

    Return:
        bool: True if the count was reached.
    """
    deadline = time.monotonic() + timeout_s
    while mock.call_count < count and time.monotonic() < deadline:
        time.sleep(0.01)
    return mock.call_count >= count


class TestLoadColumnNames(unittest.TestCase):
    """Reading and validation of the column-name file."""

    def test_reads_mapping_by_dataset(self):
        """Two datasets, three rows -> {dataset: {original: standard}}."""
        rows = [("311", "lat", "latitude", "r"), ("311", "status", "status", "r"),
                ("yelp_reviews", "date", "review_datetime", "r")]
        with tempfile.TemporaryDirectory() as folder:
            names = load_column_names(write_names(folder, rows))
        self.assertEqual(names, {"311": {"lat": "latitude", "status": "status"},
                                 "yelp_reviews": {"date": "review_datetime"}})

    def test_same_name_allowed_in_another_dataset(self):
        """address -> address in two datasets is valid."""
        rows = [("311", "address", "address", "r"), ("yelp_business", "address", "address", "r")]
        with tempfile.TemporaryDirectory() as folder:
            names = load_column_names(write_names(folder, rows))
        self.assertEqual(names["311"], names["yelp_business"])

    def test_missing_column_rejected(self):
        """File without the rule column -> ValueError."""
        with tempfile.TemporaryDirectory() as folder:
            path = write_names(folder, [("311", "lat", "latitude")], header=HEADER[:3])
            with self.assertRaises(ValueError):
                load_column_names(path)

    def test_blank_value_rejected(self):
        """Blank or space-only dataset, original or standard name -> ValueError."""
        for row in [("", "lat", "latitude", "r"), ("311", " ", "latitude", "r"), ("311", "lat", "", "r")]:
            with tempfile.TemporaryDirectory() as folder:
                with self.assertRaises(ValueError):
                    load_column_names(write_names(folder, [row]))

    def test_duplicate_original_name_rejected(self):
        """lat listed twice for 311 -> ValueError."""
        rows = [("311", "lat", "latitude", "r"), ("311", "lat", "lat_degrees", "r")]
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                load_column_names(write_names(folder, rows))

    def test_duplicate_standard_name_rejected(self):
        """Two 311 columns mapped to latitude -> ValueError."""
        rows = [("311", "lat", "latitude", "r"), ("311", "y", "latitude", "r")]
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                load_column_names(write_names(folder, rows))

    def test_invalid_standard_names_rejected(self):
        """Upper case, space, double or edge underscore, non-ASCII, trailing newline -> ValueError."""
        for standard_name in ["Zip", "zip code", "zip__code", "_zip", "zip_", "zíp", "zip\n"]:
            with tempfile.TemporaryDirectory() as folder:
                with self.assertRaises(ValueError):
                    load_column_names(write_names(folder, [("311", "zipcode", standard_name, "r")]))

    def test_committed_file_pins_all_names(self):
        """Committed file -> 20/14/9 columns, exactly the 12 renames and the 31 unchanged names."""
        names = load_column_names(COMMITTED_NAMES)
        renames = {(dataset, original): standard for dataset, mapping in names.items()
                   for original, standard in mapping.items() if original != standard}
        self.assertEqual({dataset: len(mapping) for dataset, mapping in names.items()},
                         {"311": 20, "yelp_business": 14, "yelp_reviews": 9})
        self.assertEqual(renames, {
            ("311", "objectid"): "object_id", ("311", "zipcode"): "zip_code", ("311", "lat"): "latitude",
            ("311", "lon"): "longitude", ("311", "gdb_geomattr_data"): "gdb_geom_attr_data",
            ("yelp_business", "postal_code"): "zip_code", ("yelp_business", "stars"): "business_stars",
            ("yelp_reviews", "stars"): "review_stars", ("yelp_reviews", "useful"): "useful_count",
            ("yelp_reviews", "funny"): "funny_count", ("yelp_reviews", "cool"): "cool_count",
            ("yelp_reviews", "date"): "review_datetime"})
        unchanged = {dataset: {original for original, standard in mapping.items() if original == standard}
                     for dataset, mapping in names.items()}
        self.assertEqual(unchanged, {
            "311": {"service_request_id", "status", "status_notes", "service_name", "service_code",
                    "agency_responsible", "service_notice", "requested_datetime", "updated_datetime",
                    "expected_datetime", "address", "media_url", "subject", "closed_datetime", "service_type"},
            "yelp_business": {"business_id", "name", "address", "city", "state", "latitude", "longitude",
                              "review_count", "is_open", "attributes", "categories", "hours"},
            "yelp_reviews": {"review_id", "user_id", "business_id", "text"}})


class TestStandardizeColumnNames(unittest.TestCase):
    """Renaming of table columns."""

    names = {"lat": "latitude", "zipcode": "zip_code", "objectid": "object_id"}

    def test_renames_and_keeps_everything_else(self):
        """lat, zipcode, objectid -> latitude, zip_code, object_id; values, dtypes, index and order kept."""
        table = sample_table()
        renamed = standardize_column_names(table, self.names)
        self.assertEqual(list(renamed.columns), ["latitude", "zip_code", "object_id"])
        self.assertEqual(list(renamed.index), [10, 20])
        self.assertEqual(list(renamed.dtypes), list(table.dtypes))
        self.assertEqual(renamed.to_numpy().tolist(), table.to_numpy().tolist())

    def test_input_unchanged(self):
        """Renaming a table -> the input keeps its names and values."""
        table = sample_table()
        renamed = standardize_column_names(table, self.names)
        renamed.loc[10, "latitude"] = 0.0
        pd.testing.assert_frame_equal(table, sample_table())

    def test_unlisted_column_rejected(self):
        """Column missing from the mapping -> ValueError naming it."""
        with self.assertRaisesRegex(ValueError, "objectid"):
            standardize_column_names(sample_table(), {"lat": "latitude", "zipcode": "zip_code"})

    def test_listed_but_absent_column_rejected(self):
        """Mapping lists a column the table lacks -> ValueError naming it."""
        with self.assertRaisesRegex(ValueError, "status"):
            standardize_column_names(sample_table(), {**self.names, "status": "status"})

    def test_duplicate_input_columns_rejected(self):
        """Two input columns named lat -> ValueError."""
        table = pd.DataFrame([[1.0, 2.0]], columns=["lat", "lat"])
        with self.assertRaisesRegex(ValueError, "lat"):
            standardize_column_names(table, {"lat": "latitude"})

    def test_duplicate_new_names_rejected(self):
        """lat and y both mapped to latitude -> ValueError."""
        table = pd.DataFrame({"lat": [1.0], "y": [2.0]})
        with self.assertRaisesRegex(ValueError, "latitude"):
            standardize_column_names(table, {"lat": "latitude", "y": "latitude"})


class TestLogStep(unittest.TestCase):
    """Row and column counts of pipeline steps."""

    def test_records_counts_and_returns_after(self):
        """3 x 2 table -> 2 x 3 table: one row with both counts; after is returned as is."""
        log = []
        after = pd.DataFrame({"a": [1, 2], "b": [3, 4], "c": [5, 6]})
        result = log_step(log, "311", "scope filter", pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]}), after)
        self.assertIs(result, after)
        self.assertEqual(log, [{"table": "311", "step": "scope filter", "rows_before": 3, "rows_after": 2,
                                "cols_before": 2, "cols_after": 3}])

    def test_rows_added_and_columns_removed(self):
        """(2, 3) -> (3, 2): rows_after 3, cols_after 2."""
        log = []
        log_step(log, "311", "reshape", (2, 3), (3, 2))
        self.assertEqual((log[0]["rows_after"], log[0]["cols_after"]), (3, 2))

    def test_tuple_counts_equal_table_counts(self):
        """(rows, columns) tuples -> the same row as the matching tables."""
        table_log, tuple_log = [], []
        log_step(table_log, "t", "s", sample_table(), sample_table().iloc[:1])
        log_step(tuple_log, "t", "s", (2, 3), (1, 3))
        self.assertEqual(table_log, tuple_log)

    def test_unchanged_and_empty_tables_logged(self):
        """Unchanged table and empty table -> rows logged with equal or zero counts."""
        log = []
        log_step(log, "t", "unchanged", sample_table(), sample_table())
        log_step(log, "t", "emptied", sample_table(), sample_table().iloc[0:0])
        self.assertEqual([(row["rows_before"], row["rows_after"]) for row in log], [(2, 2), (2, 0)])

    def test_rows_appended_in_order(self):
        """Three steps -> three rows in call order."""
        log = []
        for step in ["first", "second", "third"]:
            log_step(log, "t", step, (1, 1), (1, 1))
        self.assertEqual([row["step"] for row in log], ["first", "second", "third"])


class TestParsing(unittest.TestCase):
    """Blank values, whole numbers, datetimes, key and reference checks and JSON text."""

    def test_blank_values(self):
        """"", spaces and missing -> blank; "0" and "a" -> not blank."""
        self.assertEqual(blank_values(pd.Series(["", "  ", None, "0", "a"])).tolist(), [True, True, True, False, False])

    def test_parse_integers(self):
        """"7" and blank -> 7 and missing (Int64); "1.5" or "abc" -> ValueError naming the column."""
        parsed = parse_integers(pd.Series(["7", ""]), "object_id")
        self.assertEqual((str(parsed.dtype), parsed.iloc[0]), ("Int64", 7))
        self.assertTrue(pd.isna(parsed.iloc[1]))
        for bad in ["1.5", "abc", "9223372036854775808"]:
            with self.assertRaisesRegex(ValueError, "object_id"):
                parse_integers(pd.Series([bad]), "object_id")

    def test_parse_integers_exact_and_spaces(self):
        """A 2**53 + 1 ID next to a blank stays exact; " 12 " -> 12."""
        parsed = parse_integers(pd.Series(["9007199254740993", "", " 12 "]), "service_request_id")
        self.assertEqual((parsed.iloc[0], parsed.iloc[2]), (9007199254740993, 12))

    def test_parse_datetimes(self):
        """ISO text -> UTC or zone-free datetimes, blank -> missing; bad text -> ValueError naming the column."""
        utc = parse_datetimes(pd.Series(["2025-01-01T05:00:00Z", ""]), "requested_datetime", utc=True)
        self.assertEqual(str(utc.iloc[0].tz), "UTC")
        self.assertTrue(pd.isna(utc.iloc[1]))
        naive = parse_datetimes(pd.Series(["2020-01-01 10:00:00"]), "review_datetime", utc=False)
        self.assertIsNone(naive.iloc[0].tz)
        with self.assertRaisesRegex(ValueError, "requested_datetime"):
            parse_datetimes(pd.Series(["not a date"]), "requested_datetime", utc=True)

    def test_check_unique_key(self):
        """Unique key -> no error; repeated or missing key -> ValueError."""
        check_unique_key(pd.DataFrame({"id": [1, 2]}), ["id"], "t")
        for ids in [[1, 1], [1, None]]:
            with self.assertRaises(ValueError):
                check_unique_key(pd.DataFrame({"id": pd.array(ids, dtype="Int64")}), ["id"], "t")

    def test_check_references(self):
        """Values all among the keys -> no error; an unknown value -> ValueError naming the table and column."""
        check_references(pd.Series(["b1", "b1"]), pd.Series(["b1", "b2"]), "links", "business_id")
        with self.assertRaisesRegex(ValueError, "links: business_id"):
            check_references(pd.Series(["b1", "b3"]), pd.Series(["b1", "b2"]), "links", "business_id")

    def test_to_json_text(self):
        """Dicts -> JSON text as stored, index kept; missing stays missing; input unchanged; text -> TypeError."""
        values = pd.Series([{"WiFi": "u'free'", "Café": True}, None, float("nan")], index=[7, 8, 9])
        before = values.copy()
        converted = to_json_text(values, "attributes")
        self.assertEqual(converted.index.tolist(), [7, 8, 9])
        self.assertEqual(converted[7], '{"WiFi": "u\'free\'", "Café": true}')
        self.assertTrue(converted[[8, 9]].isna().all())
        pd.testing.assert_series_equal(values, before)
        with self.assertRaisesRegex(TypeError, "attributes"):
            to_json_text(pd.Series(["{}"]), "attributes")


class TestFiles(unittest.TestCase):
    """Parquet handover files, CSV tables and figures."""

    def test_parquet_round_trip(self):
        """Int64, text, UTC datetimes and missing values -> the same table after save and load."""
        table = pd.DataFrame({
            "service_request_id": pd.array([1, None], dtype="Int64"),
            "status": pd.Series(["Open", None], dtype="str"),
            "requested_datetime": pd.to_datetime(["2025-01-01T05:00:00Z", None], utc=True),
        })
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "new" / "table.parquet"
            save_parquet(table, path)
            pd.testing.assert_frame_equal(load_parquet(path), table)

    def test_missing_parquet_names_earlier_phases(self):
        """Missing file -> FileNotFoundError asking to run the earlier phases."""
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(FileNotFoundError, "earlier phases"):
                load_parquet(Path(folder) / "absent.parquet")

    def test_write_table_creates_folder_without_index(self):
        """Table with index [10, 20] -> UTF-8 CSV with header and values only."""
        table = pd.DataFrame({"a": [1, 2], "b": ["x", "Café"]}, index=[10, 20])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "new" / "table.csv"
            write_table(table, path)
            self.assertEqual(path.read_text(encoding="utf-8").splitlines(), ["a,b", "1,x", "2,Café"])

    def test_save_plot_writes_png(self):
        """Figure saved to a new folder -> PNG file exists."""
        fig, axes = plt.subplots()
        axes.plot([0, 1], [0, 1])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "new" / "plot.png"
            save_plot(fig, path)
            self.assertTrue(path.read_bytes().startswith(b"\x89PNG"))
        plt.close(fig)


class TestRunTimed(unittest.TestCase):
    """Runtime and peak memory of a stage."""

    def test_returns_result_and_passes_arguments(self):
        """sum([1, 2], start=10) as the stage -> returns 13."""
        self.assertEqual(run_timed("stage", [], 60, sum, [1, 2], start=10), 13)

    def test_records_runtime_and_peak_in_mb(self):
        """Clock 10.0 -> 12.36, readings 150 MB and 250 MB -> 2.4 s, 250.0 MB."""
        runtime = run_empty_stage([150_000_000, 250_000_000])
        self.assertEqual(runtime, [{"stage": "stage", "runtime_seconds": 2.4, "peak_memory_mb": 250.0}])

    def test_start_reading_can_be_the_peak(self):
        """Readings 300 MB at the start, 100 MB at the end -> peak 300.0 MB."""
        self.assertEqual(run_empty_stage([300_000_000, 100_000_000])[0]["peak_memory_mb"], 300.0)

    def test_background_reading_counted(self):
        """Readings 100 MB at the start, 500 MB by the sampler, then 200 MB -> peak 500.0 MB."""
        readings = itertools.chain([100_000_000, 500_000_000], itertools.repeat(200_000_000))
        runtime = []
        with patch(COMMON_MODULE + ".process_memory_bytes", side_effect=readings) as reading_mock:
            sampled = run_timed("stage", runtime, 0.01, wait_for_calls, reading_mock, 2)
        self.assertTrue(sampled)
        self.assertEqual(runtime[0]["peak_memory_mb"], 500.0)

    def test_peak_resets_per_stage(self):
        """Stage 1 peak 400 MB, stage 2 readings 100 MB -> stage 2 peak 100.0 MB."""
        first = run_empty_stage([400_000_000, 400_000_000], stage="first")
        second = run_empty_stage([100_000_000, 100_000_000], stage="second")
        self.assertEqual((first[0]["peak_memory_mb"], second[0]["peak_memory_mb"]), (400.0, 100.0))

    def test_error_propagates_without_row(self):
        """Stage raising RuntimeError -> error re-raised, no row, sampler stopped."""
        runtime = []
        with self.assertRaises(RuntimeError):
            run_timed("broken", runtime, 0.01, Mock(side_effect=RuntimeError("stage failed")))
        self.assertEqual(runtime, [])
        self.assertNotIn("memory-sampler", [thread.name for thread in threading.enumerate()])

    def test_sampler_stops_after_stage(self):
        """Finished stage -> no sampler thread left."""
        run_timed("stage", [], 0.01, Mock())
        self.assertNotIn("memory-sampler", [thread.name for thread in threading.enumerate()])

    def test_invalid_interval_rejected(self):
        """interval_s 0 or infinity -> ValueError; the stage never runs."""
        for interval_s in [0, float("inf")]:
            stage_function = Mock()
            with self.assertRaises(ValueError):
                run_timed("stage", [], interval_s, stage_function)
            stage_function.assert_not_called()


if __name__ == "__main__":
    unittest.main()
