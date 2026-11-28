"""Unit tests for run (the pipeline entry point)."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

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


# Function to build one step-count row
def phase_row(table, rows=5):
    """
    Description:
    - One row of step_counts.csv for the given table.

    Input arguments:
        table (str): Table name, e.g. "311".
        rows (int): Rows before and after.

    Return:
        dict: table, step, rows_before, rows_after, cols_before, cols_after.
    """
    return {"table": table, "step": "step", "rows_before": rows, "rows_after": rows, "cols_before": 2,
            "cols_after": 2}


class TestLoadConfig(unittest.TestCase):
    """The committed configuration files."""

    def test_committed_config_is_valid(self):
        """Committed files -> names for 3 tables, labels for 2 columns, rules for 3 tables (15 business columns)."""
        config = run.load_config()
        self.assertEqual(sorted(config["names"]), ["311", "yelp_business", "yelp_reviews"])
        self.assertEqual(sorted(config["labels"]), ["service_name", "service_type"])
        self.assertEqual(len(config["missing_rules"]["yelp_business"]), 15)


class TestCheckParameters(unittest.TestCase):
    """Validation of the run parameters."""

    def test_committed_parameters_valid(self):
        """Parameters as committed -> no error."""
        run.check_parameters()

    def test_invalid_parameters_rejected(self):
        """Bad distance, zero or fractional chunk/keyword setting, reversed bounds or bad zone -> ValueError."""
        cases = [("OUTSIDE_PHILADELPHIA_M", -1), ("MAX_DUPLICATE_SPREAD_M", float("nan")), ("REVIEW_CHUNK_SIZE", 0),
                 ("MIN_DF", 0), ("TOP_KEYWORDS", 2.5), ("SWAP_BOUNDS", {"lat": (40.1, 39.9), "lon": (-75.3, -74.9)}),
                 ("LOCAL_TIMEZONE", "Mars/Base"), ("RADIUS_M", 0), ("MATCH_BATCH_SIZE", 0),
                 ("SIMILARITY_TIE_TOLERANCE", -1)]
        for name, value in cases:
            with patch(f"run.{name}", value):
                with self.assertRaises(ValueError):
                    run.check_parameters()

    def test_evidence_radii_within_radius(self):
        """Evidence radius 300 above RADIUS_M 200, a zero radius or no radius -> ValueError."""
        for radii in [(25, 300), (0, 100), ()]:
            with patch("run.EVIDENCE_RADII_M", radii):
                with self.assertRaises(ValueError):
                    run.check_parameters()


class TestStartPhase(unittest.TestCase):
    """--from argument and the inputs of the starting phase."""

    def test_start_phase_values(self):
        """No argument -> 1; --from 3 -> 3; --from 5 or --from x -> exit with an error."""
        self.assertEqual((run.parse_start([]), run.parse_start(["--from", "3"])), (1, 3))
        for bad in ["5", "x"]:
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    run.parse_start(["--from", bad])

    def test_phase_3_needs_phase_2_outputs(self):
        """Missing files -> FileNotFoundError; incomplete, repeated or empty counts -> ValueError; complete -> ok."""
        with tempfile.TemporaryDirectory() as folder:
            processed, tables = Path(folder) / "processed", Path(folder) / "tables"
            with patch("run.PROCESSED", processed), patch("run.TABLES", tables):
                with self.assertRaisesRegex(FileNotFoundError, "--from 2"):
                    run.check_prerequisites(3)
                processed.mkdir()
                tables.mkdir()
                for name in ("requests_clean.parquet", "businesses_enriched.parquet"):
                    (processed / name).write_bytes(b"")
                complete = [phase_row(table) for table in run.PHASE2_TABLES]
                for rows in ([phase_row("strategy_a_links")], complete[:3], complete * 2):
                    pd.DataFrame(rows).to_csv(tables / "step_counts.csv", index=False)
                    with self.assertRaisesRegex(ValueError, "--from 2"):
                        run.check_prerequisites(3)
                (tables / "step_counts.csv").write_text("", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "--from 2"):
                    run.check_prerequisites(3)
                pd.DataFrame(complete).to_csv(tables / "step_counts.csv", index=False)
                run.check_prerequisites(3)


class TestUpdateStepCounts(unittest.TestCase):
    """Phase 3 rows of step_counts.csv on restarts."""

    def test_phase_2_rows_kept_and_phase_3_rows_replaced(self):
        """Phase 2 rows + old Phase 3 row, updated twice -> Phase 2 rows in order, new Phase 3 rows once."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "step_counts.csv"
            phase_2 = [phase_row("311"), phase_row("yelp_business")]
            pd.DataFrame(phase_2 + [phase_row("strategy_a_links", rows=1)]).to_csv(path, index=False)
            new_rows = [phase_row("strategy_a_links", rows=7), phase_row("complaints_integrated", rows=8)]
            for _ in range(2):
                run.update_step_counts(path, new_rows)
            pd.testing.assert_frame_equal(pd.read_csv(path), pd.DataFrame(phase_2 + new_rows))


class TestSaveChecks(unittest.TestCase):
    """Phase 3 integrity checks run before saving."""

    def test_invalid_ranks_not_saved(self):
        """Strategy C ranks 1, 3, 4 or 1, 1.5, 3 for one complaint -> ValueError, nothing written."""
        requests = pd.DataFrame({"service_request_id": pd.array([1], dtype="Int64"), "service_type": ["x"]})
        businesses = pd.DataFrame({"business_id": ["b1", "b2", "b3"]})
        a_links = pd.DataFrame({"service_request_id": pd.array([1, 1, 1], dtype="Int64"),
                                "business_id": ["b1", "b2", "b3"], "distance_m": [5.0, 6.0, 7.0]})
        for ranks in ([1, 3, 4], [1, 1.5, 3]):
            ranked = a_links.assign(cosine=[0.5, 0.4, 0.3], candidate_rank=ranks)
            with tempfile.TemporaryDirectory() as folder, patch("run.rank_candidates", return_value=ranked):
                with self.assertRaises(ValueError):
                    run.run_strategy_c(a_links, requests, businesses, None, [], Path(folder))
                self.assertEqual(list(Path(folder).iterdir()), [])

    def test_flag_mismatch_not_saved(self):
        """An integrated flag that differs from its count -> ValueError, complaints_integrated not written."""
        requests = pd.DataFrame({"service_request_id": pd.array([1, 2], dtype="Int64"), "service_type": ["x", "y"]})
        integrated = requests.assign(is_matched_a=[True, True], a_business_count=[1, 0], is_matched_b=False,
                                     b_label_count=0, is_matched_c=False, c_candidate_count=0)
        a_links = pd.DataFrame(columns=["service_request_id", "business_id", "distance_m"])
        evidence = (pd.DataFrame({"radius_m": [25]}), {"pairs": 0, "addresses": 0})
        with (tempfile.TemporaryDirectory() as folder, patch("run.radius_evidence", return_value=evidence),
              patch("run.integrate_complaints", return_value=integrated)):
            processed, tables = Path(folder) / "processed", Path(folder) / "tables"
            with self.assertRaises(ValueError):
                run.run_integration_results(requests, None, a_links, None, None, [], processed, tables)
            self.assertFalse((processed / "complaints_integrated.parquet").exists())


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
