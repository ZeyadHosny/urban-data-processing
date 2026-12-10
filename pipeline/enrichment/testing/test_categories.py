"""Unit tests for enrichment.categories."""
import unittest
import warnings

import pandas as pd

from pipeline.enrichment import category_groups, category_labels, normalize_categories

THRESHOLD = 0.95
LABEL_A, LABEL_B, LABEL_C = "abcdefghijklmnopqrst", "abcdefghijklmnopqrsx", "abcdefghijklmnopqryx"


# Function to build a small business table
def businesses_of(categories):
    """
    Description:
    - One business per categories value, with business_id x0, x1, ...

    Input arguments:
        categories (list[str]): Categories per business, e.g. ["Pizza, Restaurants"].

    Return:
        pandas.DataFrame: columns business_id, categories.
    """
    return pd.DataFrame({"business_id": [f"x{i}" for i in range(len(categories))], "categories": categories})


# Function to give the normalized categories and merges
def normalized_of(categories):
    """
    Description:
    - Run normalize_categories with the configured threshold.

    Input arguments:
        categories (list[str]): Categories per business.

    Return:
        tuple: (list of normalized categories, merges).
    """
    business, merges = normalize_categories(businesses_of(categories), THRESHOLD)
    return business["categories"].tolist(), merges


class TestCategoryLabels(unittest.TestCase):
    """Splitting of a categories value."""

    def test_split_strip_casefold(self):
        """" Pizza ,Restaurants, pizza,, " -> ["pizza", "restaurants"]."""
        self.assertEqual(category_labels(" Pizza ,Restaurants, pizza,, "), ["pizza", "restaurants"])


class TestNormalizeCategories(unittest.TestCase):
    """String matching of category labels (A)."""

    def test_merge_at_threshold_and_none_below(self):
        """Aestheticians (1 business) vs Estheticians (2) at 0.96 -> merged; pizza vs pizzas at 0.91 -> kept."""
        categories, merges = normalized_of(["Aestheticians, Pizza", "Estheticians", "Estheticians, Pizzas"])
        self.assertEqual(merges, {"aestheticians": "estheticians"})
        self.assertEqual(categories, ["estheticians, pizza", "estheticians", "estheticians, pizzas"])

    def test_pair_at_exact_threshold_merged(self):
        """Two labels scoring exactly 0.95, in 2 and 1 businesses -> the rarer maps to the other."""
        categories, merges = normalized_of([LABEL_A, LABEL_A, LABEL_B])
        self.assertEqual(merges, {LABEL_B: LABEL_A})
        self.assertEqual(categories, [LABEL_A] * 3)

    def test_equal_counts_map_to_alphabetical_first(self):
        """Estheticians and Aestheticians with 1 business each -> estheticians maps to aestheticians."""
        _, merges = normalized_of(["Estheticians", "Aestheticians"])
        self.assertEqual(merges, {"estheticians": "aestheticians"})

    def test_chained_or_ambiguous_component_unchanged(self):
        """A~B and B~C (A !~ C): counts 3/2/1 (chain) or 2/1/3 (two targets) -> warning, no change."""
        for counts in [(3, 2, 1), (2, 1, 3)]:
            categories = [label for label, count in zip((LABEL_A, LABEL_B, LABEL_C), counts) for _ in range(count)]
            with self.assertWarnsRegex(UserWarning, "ambiguous or chained"):
                normalized, merges = normalized_of(categories)
            self.assertEqual((normalized, merges), (categories, {}))

    def test_duplicates_removed_and_order_kept(self):
        """"Skin Care, Aestheticians, Estheticians" -> "skin care, estheticians"; input and other columns kept."""
        business = businesses_of(["Skin Care, Aestheticians, Estheticians", "Estheticians", "Estheticians"])
        before = business.copy()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            normalized, _ = normalize_categories(business, THRESHOLD)
        self.assertEqual(normalized["categories"].iloc[0], "skin care, estheticians")
        self.assertEqual(normalized["business_id"].tolist(), ["x0", "x1", "x2"])
        pd.testing.assert_frame_equal(business, before)

    def test_invalid_threshold_rejected(self):
        """Threshold 0 or 1.5 -> ValueError."""
        for bad in [0, 1.5]:
            with self.assertRaises(ValueError):
                normalize_categories(businesses_of(["Pizza"]), bad)


class TestCategoryGroups(unittest.TestCase):
    """Broad groups derived from label containment (G)."""

    def setUp(self):
        self.business = businesses_of(["restaurants, pizza", "restaurants, bars, nightlife", "restaurants",
                                       "nightlife, bars", "shopping, books, magazines", "shopping"])
        self.business.index = range(10, 16)

    def test_groups_by_containment(self):
        """Pizza in restaurants, bars = nightlife, books = magazines in shopping -> those 4 groups only."""
        groups = category_groups(self.business)["category_groups"].tolist()
        self.assertEqual(groups, [["restaurants"], ["bars", "nightlife", "restaurants"], ["restaurants"],
                                  ["bars", "nightlife"], ["shopping"], ["shopping"]])

    def test_groups_are_own_labels_and_column_added(self):
        """Each group list -> sorted subset of the business's labels; other columns, index and input unchanged."""
        before = self.business.copy()
        grouped = category_groups(self.business)
        for value, groups in zip(grouped["categories"], grouped["category_groups"]):
            self.assertTrue(set(groups) <= set(category_labels(value)) and groups == sorted(groups))
        self.assertEqual(list(grouped.columns), ["business_id", "categories", "category_groups"])
        pd.testing.assert_frame_equal(grouped.drop(columns="category_groups"), before)
        pd.testing.assert_frame_equal(self.business, before)

    def test_groups_use_merged_labels(self):
        """Aestheticians merged into estheticians -> estheticians covers the same 3 businesses as beauty: 2 groups."""
        business = businesses_of(["Beauty, Estheticians", "Beauty, Estheticians", "Aestheticians, Beauty"])
        self.assertEqual(category_groups(business)["category_groups"].tolist()[2], ["beauty"])
        normalized, _ = normalize_categories(business, THRESHOLD)
        self.assertEqual(category_groups(normalized)["category_groups"].tolist(), [["beauty", "estheticians"]] * 3)


if __name__ == "__main__":
    unittest.main()
