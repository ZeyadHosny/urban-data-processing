"""Unit tests for cleaning.complaint_types."""
import tempfile
import unittest
import warnings
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.cleaning import consistent_labels, load_fixed_labels, normalize_label

COMMITTED_LABELS = Path(__file__).resolve().parents[1] / "complaint_labels.csv"
THRESHOLD = 0.95


# Function to write a small fixed label list
def write_labels(folder, rows, header=("column", "label", "maps_to")):
    """
    Description:
    - Write the rows as a fixed label list.

    Input arguments:
        folder (str): Temporary folder.
        rows (list[tuple]): (column, label, maps_to) per line.
        header (tuple[str]): Column names of the file.

    Return:
        Path: the written file.
    """
    path = Path(folder) / "labels.csv"
    pd.DataFrame(rows, columns=list(header)).to_csv(path, index=False)
    return path


# Function to build a fixed list from labels of both columns
def small_fixed(names, types, threshold=THRESHOLD):
    """
    Description:
    - Fixed list with the given canonical service_name and service_type labels; close-pair warnings are ignored.

    Input arguments:
        names (list[str]): service_name labels.
        types (list[str]): service_type labels.
        threshold (float): Similarity threshold.

    Return:
        dict: result of load_fixed_labels.
    """
    rows = [("service_name", label, "") for label in names] + [("service_type", label, "") for label in types]
    with tempfile.TemporaryDirectory() as folder, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return load_fixed_labels(write_labels(folder, rows), threshold)


# Function to build a 311 table of labels
def requests_of(service_types, service_names=None):
    """
    Description:
    - service_type as given; service_name "Street Defect" unless given.

    Input arguments:
        service_types (list): service_type values.
        service_names (list): service_name values.

    Return:
        pandas.DataFrame: columns service_name, service_type.
    """
    names = service_names if service_names is not None else ["Street Defect"] * len(service_types)
    return pd.DataFrame({"service_name": names, "service_type": service_types})


# Function to map one label against a fixed list
def label_outcome(fixed, label, column="service_type"):
    """
    Description:
    - Final label, how and rounded score of one label of the given column.

    Input arguments:
        fixed (dict): Result of load_fixed_labels.
        label (str): Label as read.
        column (str): Column of the label.

    Return:
        tuple: (final_label, how, score rounded to 2 decimals or None).
    """
    values = [label] if column == "service_type" else ["Pothole Repair"]
    names = [label] if column == "service_name" else None
    _, report = consistent_labels(requests_of(values, names), fixed, THRESHOLD)
    row = report[(report["column"] == column) & (report["how"] != "blank")].iloc[0]
    score = None if pd.isna(row["score"]) else round(float(row["score"]), 2)
    return row["final_label"], row["how"], score


# Function to check that a fixed label list is rejected
def is_rejected(rows, header=("column", "label", "maps_to")):
    """
    Description:
    - Whether loading the rows raises ValueError.

    Input arguments:
        rows (list[tuple]): Lines of the list.
        header (tuple[str]): Column names.

    Return:
        bool: True if rejected.
    """
    with tempfile.TemporaryDirectory() as folder:
        path = write_labels(folder, rows, header)
        try:
            load_fixed_labels(path, THRESHOLD)
        except ValueError:
            return True
    return False


class TestNormalizeLabel(unittest.TestCase):
    """Trimming and case folding of one label."""

    def test_trims_ends_and_case_folds(self):
        """" Pothole  Repair " -> "pothole  repair" (inner spaces kept)."""
        self.assertEqual(normalize_label(" Pothole  Repair "), "pothole  repair")

    def test_blank_and_missing(self):
        """Spaces only -> ""; None, NaN and NA stay missing."""
        self.assertEqual(normalize_label("   "), "")
        self.assertIsNone(normalize_label(None))
        self.assertTrue(np.isnan(normalize_label(float("nan"))))
        self.assertIs(normalize_label(pd.NA), pd.NA)

    def test_other_type_rejected(self):
        """Number -> TypeError."""
        with self.assertRaises(TypeError):
            normalize_label(5)


class TestConsistentLabels(unittest.TestCase):
    """Mapping of labels against the fixed list."""

    @classmethod
    def setUpClass(cls):
        cls.fixed = load_fixed_labels(COMMITTED_LABELS, THRESHOLD)

    def test_mapped_examples(self):
        """Spelling variants -> mapped to the fixed label (exterior at 0.96)."""
        cases = {"Pot-hole Repairs": "pothole repair", "Graaffiti Remooval": "graffiti removal",
                 "Pothhole Repaiir": "pothole repair", "Illegall Dummping": "illegal dumping",
                 "Abandonned Vehiclle": "abandoned vehicle"}
        for label, expected in cases.items():
            self.assertEqual(label_outcome(self.fixed, label), (expected, "mapped", 1.0))
        self.assertEqual(label_outcome(self.fixed, "Property Maintenance Exterier"),
                         ("property maintenance exterior", "mapped", 0.96))

    def test_new_examples(self):
        """Scores below 0.95 -> kept as new with their best score."""
        cases = {"Grafity Removel": 0.86, "Potole Repar": 0.92, "Noise Complaint": 0.83, "Rodent Complaint": 0.73,
                 "Sidewalk Repair": 0.63}
        for label, score in cases.items():
            self.assertEqual(label_outcome(self.fixed, label), (label.casefold(), "new", score))

    def test_plural_variant_mapped(self):
        """"Complaints Against Fire or EMS" as a service_type -> "complaint against fire or ems" at 1.00."""
        self.assertEqual(label_outcome(self.fixed, "Complaints Against Fire or EMS"),
                         ("complaint against fire or ems", "mapped", 1.0))

    def test_fixed_list_order_does_not_change_result(self):
        """Fixed list written in reverse order -> the same labels and report."""
        rows = pd.read_csv(COMMITTED_LABELS, dtype=str, keep_default_na=False).iloc[::-1]
        with tempfile.TemporaryDirectory() as folder:
            path = write_labels(folder, list(rows.itertuples(index=False, name=None)))
            reversed_fixed = load_fixed_labels(path, THRESHOLD)
        requests = requests_of(["Pot-hole Repairs", "Noise Complaint", "St Light Other", ""])
        labels, report = consistent_labels(requests, self.fixed, THRESHOLD)
        reversed_labels, reversed_report = consistent_labels(requests, reversed_fixed, THRESHOLD)
        pd.testing.assert_frame_equal(reversed_labels, labels)
        pd.testing.assert_frame_equal(reversed_report, report)

    def test_exact_and_manual_labels(self):
        """Case or end spaces only -> fixed; "St Light Other" -> its manual target in each column."""
        self.assertEqual(label_outcome(self.fixed, " POTHOLE REPAIR "), ("pothole repair", "fixed", 1.0))
        self.assertEqual(label_outcome(self.fixed, "St Light Other")[:2], ("street light(other)", "mapped (manual)"))
        self.assertEqual(label_outcome(self.fixed, "St Light Other", "service_name")[:2],
                         ("street light outage", "mapped (manual)"))

    def test_tie_is_flagged(self):
        """Two fixed labels with the same best score -> kept as new, reason tie, both candidates reported."""
        fixed = small_fixed(["street defect"], ["abc dex", "abc dey"], 0.8)
        _, report = consistent_labels(requests_of(["abc de"]), fixed, 0.8)
        row = report[(report["column"] == "service_type") & (report["how"] != "blank")].iloc[0]
        self.assertEqual((row["final_label"], row["how"], row["reason"], row["closest_fixed_label"]),
                         ("abc de", "new", "tie", "abc dex | abc dey"))

    def test_threshold_boundary(self):
        """Score equal to the threshold -> mapped; threshold just above -> new."""
        score = SequenceMatcher(None, "abcdefghijk", "abcdefghij").ratio()
        for threshold, how in [(score, "mapped"), (score + 1e-9, "new")]:
            fixed = small_fixed(["street defect"], ["abcdefghij"], threshold)
            labels, _ = consistent_labels(requests_of(["abcdefghijk"]), fixed, threshold)
            self.assertEqual(labels["service_type"].iloc[0], "abcdefghij" if how == "mapped" else "abcdefghijk")

    def test_empty_cleaned_form_is_new(self):
        """"--" -> kept as new, reason empty cleaned form."""
        _, report = consistent_labels(requests_of(["--"]), self.fixed, THRESHOLD)
        row = report[(report["column"] == "service_type") & (report["how"] != "blank")].iloc[0]
        self.assertEqual((row["how"], row["reason"]), ("new", "empty cleaned form"))

    def test_blanks_reported_once_per_column(self):
        """"", spaces and missing -> left as they are, one blank row with 3 rows; rows add up per column."""
        labels, report = consistent_labels(requests_of(["", "  ", None, "Pothole Repair"]), self.fixed, THRESHOLD)
        self.assertEqual(labels["service_type"].tolist()[:2], ["", ""])
        self.assertTrue(pd.isna(labels["service_type"].iloc[2]))
        blank = report[(report["column"] == "service_type") & (report["how"] == "blank")]
        self.assertEqual(blank["rows"].tolist(), [3])
        self.assertEqual(report.groupby("column")["rows"].sum().to_dict(), {"service_name": 4, "service_type": 4})

    def test_columns_matched_separately(self):
        """A service_type label used as service_name -> new there (each column has its own list)."""
        labels, _ = consistent_labels(requests_of(["Pothole Repair"], ["Pothole Repair"]), self.fixed, THRESHOLD)
        self.assertEqual(labels.iloc[0].tolist(), ["pothole repair", "pothole repair"])
        _, report = consistent_labels(requests_of(["Pothole Repair"], ["Pothole Repair"]), self.fixed, THRESHOLD)
        self.assertEqual(report.set_index("column").loc["service_name"].iloc[0]["how"], "new")

    def test_unicode_kept_when_unmatched(self):
        """"Réparation Spéciale" -> "réparation spéciale" (new)."""
        labels, _ = consistent_labels(requests_of(["Réparation Spéciale"]), self.fixed, THRESHOLD)
        self.assertEqual(labels["service_type"].iloc[0], "réparation spéciale")

    def test_order_independent_and_idempotent(self):
        """Reversed rows -> same label per row and same report; a second run changes nothing."""
        requests = requests_of(["Pot-hole Repairs", "Noise Complaint", "", "Graffiti Removal"])
        labels, report = consistent_labels(requests, self.fixed, THRESHOLD)
        reversed_labels, reversed_report = consistent_labels(requests.iloc[::-1], self.fixed, THRESHOLD)
        pd.testing.assert_frame_equal(reversed_labels.sort_index(), labels)
        pd.testing.assert_frame_equal(reversed_report, report)
        again, _ = consistent_labels(labels, self.fixed, THRESHOLD)
        pd.testing.assert_frame_equal(again, labels)

    def test_index_order_and_input_kept(self):
        """Requests with index [7, 3] -> index and other columns kept; input unchanged."""
        requests = requests_of(["Pot-hole Repairs", "Noise Complaint"]).assign(status="Open").set_axis([7, 3])
        before = requests.copy()
        labels, _ = consistent_labels(requests, self.fixed, THRESHOLD)
        self.assertEqual((list(labels.index), list(labels.columns)), ([7, 3], ["service_name", "service_type",
                                                                              "status"]))
        pd.testing.assert_frame_equal(requests, before)

    def test_empty_input(self):
        """No rows -> no rows, only the two blank rows (0 rows each) in the report."""
        labels, report = consistent_labels(requests_of([]), self.fixed, THRESHOLD)
        self.assertEqual((len(labels), report["rows"].tolist()), (0, [0, 0]))


class TestLoadFixedLabels(unittest.TestCase):
    """Checks of the fixed label list."""

    def test_bad_lists_rejected(self):
        """Bad header or column, unknown column, blank, unnormalized, repeat, same form, bad maps_to -> ValueError."""
        base = [("service_name", "street defect", ""), ("service_type", "pothole repair", "")]
        cases = [([row[:2] for row in base], ("column", "label")), (base + [("status", "open", "")], None),
                 (base[:1], None), (base + [("service_type", " ", "")], None),
                 (base + [("service_type", "Ditch Repair", "")], None),
                 (base + [("service_type", "pothole repair", "")], None),
                 (base + [("service_type", "pot-hole repairs", "")], None),
                 (base + [("service_type", "--", "")], None),
                 (base + [("service_type", "st light", "street light")], None),
                 (base + [("service_type", "a", "pothole repair"), ("service_type", "b", "a")], None)]
        for rows, header in cases:
            self.assertTrue(is_rejected(rows, header) if header else is_rejected(rows))

    def test_invalid_threshold_rejected(self):
        """Threshold 0, above 1 or infinite -> ValueError."""
        for threshold in [0, 1.5, float("inf")]:
            with tempfile.TemporaryDirectory() as folder:
                path = write_labels(folder, [("service_name", "x", ""), ("service_type", "y", "")])
                with self.assertRaises(ValueError):
                    load_fixed_labels(path, threshold)

    def test_close_fixed_pair_warns(self):
        """Two fixed labels scoring >= threshold -> warning only."""
        rows = [("service_name", "x", ""), ("service_type", "abcdefghijk", ""), ("service_type", "abcdefghij", "")]
        with tempfile.TemporaryDirectory() as folder:
            path = write_labels(folder, rows)
            with self.assertWarns(UserWarning):
                load_fixed_labels(path, THRESHOLD)

    def test_committed_list_pinned(self):
        """Committed list -> 49 service_name and 86 service_type labels, 2 manual mappings, no warning."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            fixed = load_fixed_labels(COMMITTED_LABELS, THRESHOLD)
        self.assertEqual({column: len(labels) for column, labels in fixed.items()},
                         {"service_name": 49, "service_type": 86})
        self.assertEqual({column: {label: target for label, target in labels.items() if target}
                          for column, labels in fixed.items()},
                         {"service_name": {"st light other": "street light outage"},
                          "service_type": {"st light other": "street light(other)"}})


if __name__ == "__main__":
    unittest.main()
