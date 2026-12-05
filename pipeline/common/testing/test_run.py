"""Unit tests for run (the pipeline entry point)."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import run

STAGE_RESULTS = {"loading_and_cleaning": (None, None, None), "integration_shared": (None, None),
                 "strategy_b": (None, None)}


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


# Function to stand in for run_timed
def fake_run_timed(stage, runtime, interval_s, function, *args, **kwargs):
    """
    Description:
    - Record the stage without running it.

    Input arguments:
        stage (str): Stage name.
        runtime (list): Runtime rows; one row is appended.
        interval_s, function, args, kwargs: Ignored.

    Return:
        object: a placeholder shaped like the stage's result.
    """
    runtime.append({"stage": stage, "runtime_seconds": 1.0, "peak_memory_mb": 2.0})
    return STAGE_RESULTS.get(stage)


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


# Function to write a small raw 311 file
def write_311(folder):
    """
    Description:
    - Three requests with the file's 20 columns: graffiti removal, an information request and a "service not needed"
      request, each at its own point.

    Input arguments:
        folder (str): Temporary folder.

    Return:
        Path: the written CSV.
    """
    columns = ["objectid", "service_request_id", "status", "status_notes", "service_name", "service_code",
               "agency_responsible", "service_notice", "requested_datetime", "updated_datetime", "expected_datetime",
               "address", "zipcode", "media_url", "lat", "lon", "subject", "closed_datetime", "gdb_geomattr_data",
               "service_type"]
    labels = [("Graffiti Removal", "Graffiti Removal"), ("Information Request", "Information Request"),
              ("Graffiti Removal", "Service Not Needed")]
    rows = []
    for i, (name, service_type) in enumerate(labels):
        row = dict.fromkeys(columns, "")
        row.update({"objectid": str(i + 1), "service_request_id": str(101 + i), "status": "Open", "service_name": name,
                    "service_type": service_type, "requested_datetime": "2025-03-01T14:00:00Z",
                    "updated_datetime": "2025-03-02T14:00:00Z", "address": f"{i + 1} Main St", "zipcode": "19103",
                    "lat": str(39.95 + i / 100), "lon": "-75.16"})
        rows.append(row)
    path = Path(folder) / "311.csv"
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)
    return path


# Function to write small Yelp business and review files
def write_yelp(folder):
    """
    Description:
    - Two Philadelphia businesses, b1 on the 311 reference point and b2 about 28 km north of it, with one review each.

    Input arguments:
        folder (str): Temporary folder.

    Return:
        dict: {"business": Path, "review": Path}.
    """
    businesses = [{"business_id": business_id, "name": name, "address": "1 Main St", "city": "Philadelphia",
                   "state": "PA", "postal_code": "19103", "latitude": latitude, "longitude": -75.16, "stars": 4.0,
                   "review_count": 1, "is_open": 1, "attributes": None, "categories": "Restaurants, Pizza",
                   "hours": None}
                  for business_id, name, latitude in [("b1", "Cafe A", 39.95), ("b2", "Cafe B", 40.20)]]
    reviews = [{"review_id": f"r{i}", "user_id": "u1", "business_id": business_id, "stars": 5.0, "useful": 0,
                "funny": 0, "cool": 0, "text": "good food", "date": "2020-01-01 10:00:00"}
               for i, business_id in enumerate(["b1", "b2"], start=1)]
    paths = {"business": Path(folder) / "business.json", "review": Path(folder) / "review.json"}
    pd.DataFrame(businesses).to_json(paths["business"], orient="records", lines=True)
    pd.DataFrame(reviews).to_json(paths["review"], orient="records", lines=True)
    return paths


class TestLoadConfig(unittest.TestCase):
    """The committed configuration files."""

    def test_committed_config_is_valid(self):
        """Committed files -> names for 3 tables, labels for 2 columns, 14 business rules, 10 heatmap types."""
        config = run.load_config()
        self.assertEqual(sorted(config["names"]), ["311", "yelp_business", "yelp_reviews"])
        self.assertEqual(sorted(config["labels"]), ["service_name", "service_type"])
        self.assertEqual(len(config["missing_rules"]["yelp_business"]), 14)
        self.assertEqual(len(config["heatmap_types"]), 10)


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
                 ("SIMILARITY_TIE_TOLERANCE", -1), ("TOP_ZIPS", 0), ("HEXBIN_WIDTH_M", -400),
                 ("MAP_ZIP_LABELS", 0)]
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
        """No argument -> 1; --from 3 or 4 -> 3 or 4; --from 5 or --from x -> exit with an error."""
        self.assertEqual([run.parse_start(argv) for argv in ([], ["--from", "3"], ["--from", "4"])], [1, 3, 4])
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


    def test_phase_4_needs_phase_3_outputs(self):
        """Missing integrated complaints -> FileNotFoundError naming --from 3; all three files -> ok."""
        with tempfile.TemporaryDirectory() as folder:
            processed = Path(folder)
            with patch("run.PROCESSED", processed):
                with self.assertRaisesRegex(FileNotFoundError, "--from 3"):
                    run.check_prerequisites(4)
                for name in ("complaints_integrated.parquet", "businesses_enriched.parquet",
                             "strategy_a_links.parquet"):
                    (processed / name).write_bytes(b"")
                run.check_prerequisites(4)


class TestRuntimeFile(unittest.TestCase):
    """runtime.csv is written by full runs only."""

    def test_full_run_only(self):
        """Stages mocked: --from 4 -> no runtime.csv; full run -> runtime.csv with one row per stage (11)."""
        with (tempfile.TemporaryDirectory() as folder, patch("run.TABLES", Path(folder)),
              patch("run.check_prerequisites"), patch("run.run_timed", fake_run_timed),
              contextlib.redirect_stdout(io.StringIO())):
            run.main(["--from", "4"])
            self.assertFalse((Path(folder) / "runtime.csv").exists())
            run.main([])
            self.assertEqual(len(pd.read_csv(Path(folder) / "runtime.csv")), 11)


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


class TestCleaningSteps(unittest.TestCase):
    """Removal steps inside the Phase 2 cleaning functions, on small raw files."""

    def setUp(self):
        self.config = run.load_config()
        self.reports = {"location_checks": [], "missing_values": [], "complaint_labels": []}

    def test_non_complaints_removed_after_reference(self):
        """Graffiti, information request, service not needed -> 1 complaint kept; reference keeps all 3 points."""
        log = []
        with tempfile.TemporaryDirectory() as folder, patch("run.FILE_311", write_311(folder)):
            requests, reference = run.clean_requests(self.config, log, self.reports)
        self.assertEqual(requests["service_request_id"].tolist(), [101])
        self.assertEqual(len(reference[0]), 3)
        self.assertEqual((log[-1]["step"], log[-1]["rows_before"], log[-1]["rows_after"]),
                         ("remove non-complaints", 3, 1))

    def test_far_business_and_its_review_removed(self):
        """b2 about 28 km from the 311 point -> removed with its review (not remapped); flag column dropped."""
        log = []
        with tempfile.TemporaryDirectory() as folder:
            files = write_yelp(folder)
            with patch.dict("run.YELP_FILES", files):
                business, scope_ids, id_map = run.clean_businesses(self.config, log, self.reports,
                                                                   ([39.95], [-75.16]))
                reviews = run.clean_reviews(self.config, log, self.reports, business, scope_ids, id_map)
        self.assertEqual(business["business_id"].tolist(), ["b1"])
        self.assertNotIn("outside_philadelphia", business.columns)
        removal = next(row for row in log if row["step"] == "remove points outside Philadelphia")
        self.assertEqual((removal["rows_before"], removal["rows_after"]), (2, 1))
        self.assertEqual((reviews["review_id"].tolist(), id_map), (["r1"], {}))


class TestEnrichedBusinesses(unittest.TestCase):
    """Saving the enriched businesses after cleaning."""

    def test_saved_without_attributes_or_hours(self):
        """Attributes and hours missing for every business -> both columns dropped, enriched file still saved."""
        log, reports = [], {"location_checks": [], "missing_values": [], "complaint_labels": []}
        with tempfile.TemporaryDirectory() as folder:
            with patch.dict("run.YELP_FILES", write_yelp(folder)), contextlib.redirect_stdout(io.StringIO()):
                business, _, _ = run.clean_businesses(run.load_config(), log, reports, ([39.95], [-75.16]))
                run.run_business_categories(business, log, Path(folder), Path(folder))
            saved = pd.read_parquet(Path(folder) / "businesses_enriched.parquet")
        self.assertEqual(saved["business_id"].tolist(), ["b1"])
        self.assertFalse({"attributes", "hours"} & set(saved.columns))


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
