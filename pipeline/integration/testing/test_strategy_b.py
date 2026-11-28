"""Unit tests for integration.strategy_b."""
import math
import unittest

from pipeline.integration import fit_label_vectorizer, match_types

TOLERANCE = 1e-12


class TestStrategyB(unittest.TestCase):
    """Complaint types matched to their most similar category labels."""

    def setUp(self):
        self.types = ["pothole repair", "graffiti removal", "noise complaint"]
        self.labels = ["auto repair", "hair removal", "tire repair", "shoe repair shop", "pizza"]
        self.vectorizer = fit_label_vectorizer(self.types, self.labels)

    def test_ties_kept_and_lower_scores_dropped(self):
        """Pothole repair -> auto repair and tire repair (tied), not shoe repair shop; graffiti -> hair removal."""
        mapping = match_types(self.vectorizer, self.types, self.labels, TOLERANCE)
        self.assertEqual(mapping[["service_type", "category_label"]].values.tolist(),
                         [["pothole repair", "auto repair"], ["pothole repair", "tire repair"],
                          ["graffiti removal", "hair removal"]])
        self.assertAlmostEqual(mapping["cosine"].iloc[0], mapping["cosine"].iloc[1], places=12)

    def test_tolerance(self):
        """Tolerance 1 -> every positive label of pothole repair kept, shoe repair shop included."""
        mapping = match_types(self.vectorizer, self.types, self.labels, 1.0)
        labels = mapping.loc[mapping["service_type"] == "pothole repair", "category_label"].tolist()
        self.assertEqual(labels, ["auto repair", "tire repair", "shoe repair shop"])

    def test_positive_scores_only(self):
        """A type sharing no word with any label -> no row; every kept score > 0."""
        mapping = match_types(self.vectorizer, self.types, self.labels, TOLERANCE)
        self.assertNotIn("noise complaint", mapping["service_type"].tolist())
        self.assertTrue((mapping["cosine"] > 0).all())

    def test_text_in_both_lists_fitted_once(self):
        """Type "auto" also a label -> 2 documents, idf of "auto" = ln(3 / 2) + 1."""
        vectorizer = fit_label_vectorizer(["auto"], ["auto", "repair"])
        self.assertAlmostEqual(vectorizer.idf_[vectorizer.vocabulary_["auto"]], math.log(3 / 2) + 1)


if __name__ == "__main__":
    unittest.main()
