"""Unit tests for cleaning.location."""
import unittest

import pandas as pd

from pipeline.cleaning import clean_coordinates, clean_zip, flag_outside_philadelphia, remove_outside_philadelphia

BOUNDS = {"lat": (39.87, 40.14), "lon": (-75.28, -74.95)}


class TestCleanCoordinates(unittest.TestCase):
    """Parsing, swapped pairs, valid ranges and zeros."""

    def test_each_check_and_its_counts(self):
        """Valid, blank, half, text, infinite, swapped, out-of-range and zero pairs -> expected values and counts."""
        table = pd.DataFrame({"latitude": ["39.95", "", "39.95", "abc", "inf", "-75.16", "95", "0", "40.0"],
                              "longitude": ["-75.16", "", "", "-75.16", "-75.16", "39.95", "-75.16", "-75.16", "0"]})
        cleaned, rows = clean_coordinates(table, "latitude", "longitude", BOUNDS)
        self.assertEqual(cleaned.iloc[[0, 5]].to_numpy().tolist(), [[39.95, -75.16], [39.95, -75.16]])
        self.assertTrue(cleaned.iloc[[1, 2, 3, 4, 6, 7, 8]].isna().all().all())
        counts = {row["check"]: (row["changed_count"], row["newly_missing_count"], row["already_missing_count"])
                  for row in rows}
        self.assertEqual(counts, {"coordinates: parse": (pd.NA, 3, 1), "coordinates: swapped": (1, pd.NA, pd.NA),
                                  "coordinates: valid range": (pd.NA, 1, pd.NA),
                                  "coordinates: zero": (pd.NA, 2, pd.NA)})

    def test_numeric_input_rows_and_input_kept(self):
        """Float input, index [5, 9] -> float output, same index; the input is unchanged."""
        table = pd.DataFrame({"latitude": [39.95, None], "longitude": [-75.16, None]}, index=[5, 9])
        before = table.copy()
        cleaned, _ = clean_coordinates(table, "latitude", "longitude", BOUNDS)
        self.assertEqual((list(cleaned.index), str(cleaned["latitude"].dtype)), ([5, 9], "float64"))
        pd.testing.assert_frame_equal(table, before)


class TestCleanZip(unittest.TestCase):
    """5-digit ZIP format."""

    def test_format_rule(self):
        """Suffix after 5 digits dropped; run-on digits, prefix text, short values -> missing; blanks kept."""
        zips = pd.Series(["19103-1234", "19103 PA", "19103.0", " 19104 ", "19105", "191035", "PA 19103", "1910", ""])
        cleaned, row = clean_zip(zips)
        self.assertEqual(cleaned.iloc[:5].tolist(), ["19103", "19103", "19103", "19104", "19105"])
        self.assertTrue(cleaned.iloc[5:8].isna().all())
        self.assertEqual(cleaned.iloc[8], "")
        self.assertEqual((row["changed_count"], row["newly_missing_count"], row["already_missing_count"]), (4, 3, 1))


class TestFlagOutsidePhiladelphia(unittest.TestCase):
    """Businesses far from every 311 point."""

    def test_flag_values_and_counts(self):
        """Business on a 311 point -> False, about 2.2 km away -> True, no point -> missing; rows kept."""
        business = pd.DataFrame({"latitude": [39.95, 39.97, None], "longitude": [-75.16, -75.16, None]})
        flagged, row = flag_outside_philadelphia(business, [39.95, 39.951], [-75.16, -75.16], 1000)
        self.assertEqual(flagged["outside_philadelphia"].tolist()[:2], [False, True])
        self.assertTrue(pd.isna(flagged["outside_philadelphia"].iloc[2]))
        self.assertEqual((row["flagged_count"], row["already_missing_count"]), (1, 1))
        self.assertEqual(list(flagged.columns), ["latitude", "longitude", "outside_philadelphia"])

    def test_empty_reference_gives_missing(self):
        """No reference points -> every flag missing, nothing flagged."""
        business = pd.DataFrame({"latitude": [39.95], "longitude": [-75.16]})
        flagged, row = flag_outside_philadelphia(business, [], [], 1000)
        self.assertTrue(flagged["outside_philadelphia"].isna().all())
        self.assertEqual((row["flagged_count"], row["already_missing_count"]), (0, 1))

    def test_flagged_rows_and_column_removed(self):
        """Flags False, True, missing -> rows 1 and 3 kept in order, flag column dropped, input unchanged."""
        business = pd.DataFrame({"business_id": ["b1", "b2", "b3"],
                                 "outside_philadelphia": pd.array([False, True, None], dtype="boolean")},
                                index=[10, 11, 12])
        before = business.copy()
        kept = remove_outside_philadelphia(business)
        self.assertEqual((kept["business_id"].tolist(), kept.index.tolist()), (["b1", "b3"], [10, 12]))
        self.assertEqual(list(kept.columns), ["business_id"])
        pd.testing.assert_frame_equal(business, before)


if __name__ == "__main__":
    unittest.main()
