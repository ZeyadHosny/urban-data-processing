"""Unit tests for common.text."""
import unittest
from unittest.mock import Mock, patch

from nltk.stem import PorterStemmer

from pipeline.common import analyze, clear_stem_cache

# Module of the text implementation, used only as a patch target (where its names are looked up).
TEXT_MODULE = "pipeline.common.implementation.text"


class TestAnalyze(unittest.TestCase):
    """Letter tokens, stopwords and Porter stems."""

    def tearDown(self):
        clear_stem_cache()

    def test_tokens_are_letter_runs(self):
        """"Pizza42 x_y wifi!" -> ["pizza", "wifi"] (digits, "_" and punctuation split; single letters dropped)."""
        self.assertEqual(analyze("Pizza42 x_y wifi!"), ["pizza", "wifi"])

    def test_lowercase_unicode_letters(self):
        """"CAFÉ Crème" -> ["café", "crème"]."""
        self.assertEqual(analyze("CAFÉ Crème"), ["café", "crème"])

    def test_unicode_numbers_split_words(self):
        """"pizza²pasta ½½" -> ["pizza", "pasta"] (number characters are not letters)."""
        self.assertEqual(analyze("pizza²pasta ½½"), ["pizza", "pasta"])

    def test_stopwords_removed(self):
        """"The food was not great" -> ["food", "great"]."""
        self.assertEqual(analyze("The food was not great"), ["food", "great"])

    def test_porter_stems(self):
        """"running cats amazing" -> ["run", "cat", "amaz"]."""
        self.assertEqual(analyze("running cats amazing"), ["run", "cat", "amaz"])

    def test_cache_limit(self):
        """"running cats running" with a cache of 1 or 10 words -> 3 or 2 stemmer calls, the same stems."""
        for limit, calls in [(1, 3), (10, 2)]:
            clear_stem_cache()
            stemmer = Mock(wraps=PorterStemmer())
            with patch(TEXT_MODULE + ".STEMMER", stemmer), patch(TEXT_MODULE + ".STEM_CACHE_SIZE", limit):
                self.assertEqual(analyze("running cats running"), ["run", "cat", "run"])
            self.assertEqual(stemmer.stem.call_count, calls)

    def test_clear_stem_cache(self):
        """"running" twice, cache cleared, "running" again -> 2 stemmer calls."""
        clear_stem_cache()
        stemmer = Mock(wraps=PorterStemmer())
        with patch(TEXT_MODULE + ".STEMMER", stemmer):
            analyze("running")
            analyze("running")
            clear_stem_cache()
            analyze("running")
        self.assertEqual(stemmer.stem.call_count, 2)


if __name__ == "__main__":
    unittest.main()
