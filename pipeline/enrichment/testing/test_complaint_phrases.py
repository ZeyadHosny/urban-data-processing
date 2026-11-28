"""Unit tests for enrichment.complaint_phrases."""
import unittest

import pandas as pd

from pipeline.enrichment import summarize_complaints


class TestSummarizeComplaints(unittest.TestCase):
    """Whole-label n-grams counted by requests."""

    def setUp(self):
        self.requests = pd.DataFrame({"service_type": ["rubbish collection", "street light(other)", "pothole repair",
                                                       "rubbish collection", "street light(other)", "graffiti"]})

    def test_counts_words_and_share(self):
        """6 requests, 4 labels -> one row per label; "street light(other)" has 2 words; shares sum to 1."""
        phrases = summarize_complaints(self.requests).set_index("ngram")
        self.assertEqual(phrases.loc["street light(other)", ["n_words", "requests"]].tolist(), [2, 2])
        self.assertEqual(phrases.loc["graffiti", "n_words"], 1)
        self.assertAlmostEqual(phrases.loc["rubbish collection", "share"], 2 / 6)
        self.assertEqual(phrases["requests"].sum(), 6)
        self.assertAlmostEqual(phrases["share"].sum(), 1.0)

    def test_order_requests_then_ngram(self):
        """Ties in requests -> ordered by n-gram; the input table is unchanged."""
        before = self.requests.copy()
        phrases = summarize_complaints(self.requests)
        self.assertEqual(phrases["ngram"].tolist(), ["rubbish collection", "street light(other)", "graffiti",
                                                     "pothole repair"])
        self.assertEqual(list(phrases.columns), ["ngram", "n_words", "requests", "share"])
        pd.testing.assert_frame_equal(self.requests, before)

    def test_blank_label_rejected(self):
        """A missing or blank label -> ValueError naming the column."""
        for bad in [None, " "]:
            requests = pd.DataFrame({"service_type": ["graffiti", bad]})
            with self.assertRaisesRegex(ValueError, "service_type"):
                summarize_complaints(requests)


if __name__ == "__main__":
    unittest.main()
