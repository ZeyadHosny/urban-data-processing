"""Unit tests for cleaning.missing_values."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from pipeline.cleaning import drop_dependent_reviews, handle_missing, load_missing_rules
from pipeline.common import load_column_names

COMMITTED_RULES = Path(__file__).resolve().parents[1] / "missing_value_rules.csv"
COLUMN_NAMES = Path(__file__).resolve().parents[2] / "common" / "column_names.csv"
SCHEMAS = {"t": ["id", "address", "note", "empty"]}


# Function to write a small rules file
def write_rules(folder, rows, header=("dataset", "column", "strategy", "fill", "reason")):
    """
    Description:
    - Write the rows as a missing-value rules file.

    Input arguments:
        folder (str): Temporary folder.
        rows (list[tuple]): (dataset, column, strategy, fill, reason) per line.
        header (tuple[str]): Column names of the file.

    Return:
        Path: the written file.
    """
    path = Path(folder) / "rules.csv"
    pd.DataFrame(rows, columns=list(header)).to_csv(path, index=False)
    return path


# Function to build rules for the test table
def rules_for(note_strategy="keep_missing", note_fill=""):
    """
    Description:
    - id and address drop_row, note as given, empty keep_missing.

    Input arguments:
        note_strategy (str): Strategy of the note column.
        note_fill (str): Fill of the note column.

    Return:
        dict: result of load_missing_rules.
    """
    rows = [("t", "id", "drop_row", "", "key"), ("t", "address", "drop_row", "", "location"),
            ("t", "note", note_strategy, note_fill, "text"), ("t", "empty", "keep_missing", "", "unused")]
    with tempfile.TemporaryDirectory() as folder:
        return load_missing_rules(write_rules(folder, rows), SCHEMAS)


# Function to build the test table
def sample_table():
    """
    Description:
    - Five rows: complete, missing id, address "-", blank note, note "b"; the empty column is blank everywhere.

    Input arguments:
        None.

    Return:
        pandas.DataFrame: columns id, address, note, empty.
    """
    return pd.DataFrame({"id": ["1", None, "3", "4", "5"], "address": ["1 Main St", "2 Main St", "-", "4 Main St",
                                                                       "5 Main St"],
                         "note": ["a", "x", "y", "  ", "b"], "empty": ["", " ", None, "", ""]})


class TestLoadMissingRules(unittest.TestCase):
    """Checks of the rules file."""

    def test_bad_rules_rejected(self):
        """Missing header, unknown or unlisted column, duplicate, bad strategy or fill, blank reason -> ValueError."""
        base = [("t", "id", "drop_row", "", "r"), ("t", "address", "drop_row", "", "r"),
                ("t", "note", "keep_missing", "", "r"), ("t", "empty", "keep_missing", "", "r")]
        cases = [base[:3] + [("t", "other", "keep_missing", "", "r")], base[:3], base + [base[0]],
                 base[:3] + [("t", "empty", "guess", "", "r")],
                 base[:3] + [("t", "empty", "keep_missing", "mean", "r")],
                 base[:3] + [("t", "empty", "impute", "", "r")], base[:3] + [("t", "empty", "keep_missing", "", " ")]]
        for rows in cases:
            with tempfile.TemporaryDirectory() as folder:
                with self.assertRaises(ValueError):
                    load_missing_rules(write_rules(folder, rows), SCHEMAS)
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                load_missing_rules(write_rules(folder, [row[:4] for row in base], header=("dataset", "column",
                                                                                         "strategy", "fill")), SCHEMAS)

    def test_committed_rules_cover_every_column(self):
        """Committed file vs the column-name file -> 20, 14 and 9 rules; Yelp address is drop_row; nothing imputed."""
        schemas = {dataset: list(names.values()) for dataset, names in load_column_names(COLUMN_NAMES).items()}
        rules = load_missing_rules(COMMITTED_RULES, schemas)
        self.assertEqual({dataset: len(columns) for dataset, columns in rules.items()},
                         {"311": 20, "yelp_business": 14, "yelp_reviews": 9})
        self.assertEqual(rules["yelp_business"]["address"]["strategy"], "drop_row")
        self.assertFalse(any(rule["strategy"] == "impute" for columns in rules.values() for rule in columns.values()))


class TestHandleMissing(unittest.TestCase):
    """Applying the rules to a table."""

    def test_required_column_missing_everywhere_rejected(self):
        """A drop_row column missing in every row -> ValueError naming it."""
        rows = [("t", "id", "drop_row", "", "key"), ("t", "address", "drop_row", "", "location"),
                ("t", "note", "keep_missing", "", "text"), ("t", "empty", "drop_row", "", "required")]
        with tempfile.TemporaryDirectory() as folder:
            rules = load_missing_rules(write_rules(folder, rows), SCHEMAS)
        with self.assertRaisesRegex(ValueError, "empty"):
            handle_missing(sample_table(), "t", rules)

    def test_rows_columns_and_report(self):
        """Missing id and address "-" -> rows dropped; empty column dropped; blank note -> NA; report per column."""
        cleaned, report = handle_missing(sample_table(), "t", rules_for())
        self.assertEqual((cleaned["id"].tolist(), list(cleaned.columns)), (["1", "4", "5"], ["id", "address", "note"]))
        self.assertTrue(pd.isna(cleaned.loc[3, "note"]))
        self.assertEqual(report["column"].tolist(), ["id", "address", "note", "empty"])
        self.assertEqual(report["missing_before"].tolist(), [1, 1, 1, 5])
        self.assertEqual(report["missing_after"].tolist()[:3], [0, 0, 1])
        self.assertTrue(pd.isna(report["missing_after"].iloc[3]))
        self.assertEqual(report["strategy"].tolist(), ["drop_row", "drop_row", "keep_missing", "drop_column"])

    def test_impute_most_frequent_smallest_on_tie(self):
        """Note values a, x, y, b (one each) -> the blank note becomes "a"."""
        cleaned, _ = handle_missing(sample_table(), "t", rules_for("impute", "most_frequent"))
        self.assertEqual(cleaned.loc[3, "note"], "a")

    def test_impute_without_observed_value_rejected(self):
        """Note observed only in a dropped row -> ValueError."""
        table = sample_table().assign(note=["", "", "z", "", ""])
        with self.assertRaises(ValueError):
            handle_missing(table, "t", rules_for("impute", "most_frequent"))

    def test_non_text_values_not_missing(self):
        """A dict and None -> the dict is not missing, None is."""
        schemas = {"b": ["business_id", "attributes"]}
        rows = [("b", "business_id", "drop_row", "", "key"), ("b", "attributes", "drop_row", "", "data")]
        with tempfile.TemporaryDirectory() as folder:
            rules = load_missing_rules(write_rules(folder, rows), schemas)
        table = pd.DataFrame({"business_id": ["b1", "b2"], "attributes": [{"WiFi": "free"}, None]})
        self.assertEqual(handle_missing(table, "b", rules)[0]["business_id"].tolist(), ["b1"])

    def test_input_unchanged(self):
        """With and without removed rows, blank normalization and imputation -> the input keeps its values."""
        table = sample_table()
        handle_missing(table, "t", rules_for())
        pd.testing.assert_frame_equal(table, sample_table())
        complete = sample_table().iloc[[0, 3, 4]].assign(empty=["e", "e", "e"])
        before = complete.copy()
        for strategy, fill in [("keep_missing", ""), ("impute", "most_frequent")]:
            handle_missing(complete, "t", rules_for(strategy, fill))
            pd.testing.assert_frame_equal(complete, before)


class TestDropDependentReviews(unittest.TestCase):
    """Reviews of removed businesses."""

    def test_keeps_reviews_of_kept_businesses(self):
        """Business b2 removed -> its review removed, order kept."""
        reviews = pd.DataFrame({"review_id": ["r1", "r2", "r3"], "business_id": ["b1", "b2", "b1"]})
        business = pd.DataFrame({"business_id": ["b1"]})
        self.assertEqual(drop_dependent_reviews(reviews, business)["review_id"].tolist(), ["r1", "r3"])


if __name__ == "__main__":
    unittest.main()
