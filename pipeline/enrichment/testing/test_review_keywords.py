"""Unit tests for enrichment.review_keywords."""
import unittest

import pandas as pd

from pipeline.common import clear_stem_cache
from pipeline.enrichment import review_keywords


# Function to build a small review table
def reviews_of(rows):
    """
    Description:
    - One review per (business_id, text) pair, with review_id r0, r1, ...

    Input arguments:
        rows (list[tuple]): (business_id, text) per review, e.g. [("b1", "great pizza")].

    Return:
        pandas.DataFrame: columns review_id, business_id, text.
    """
    return pd.DataFrame({"review_id": [f"r{i}" for i in range(len(rows))],
                         "business_id": [business_id for business_id, _ in rows],
                         "text": [text for _, text in rows]})


# Function to give the keywords per business
def keywords_by_business(reviews, min_df, top_k):
    """
    Description:
    - Run review_keywords and map each business to its keywords.

    Input arguments:
        reviews (pandas.DataFrame): Reviews.
        min_df (int): Minimum number of businesses per term.
        top_k (int): Terms kept per business.

    Return:
        dict: {business_id: list of stems}.
    """
    table = review_keywords(reviews, min_df, top_k)
    return dict(zip(table["business_id"], table["review_keywords"]))


class TestReviewKeywords(unittest.TestCase):
    """Top TF-IDF terms of all reviews of each business."""

    def setUp(self):
        self.reviews = reviews_of([("b1", "Pizza pizza pasta"), ("b2", "pizza burger"), ("b1", "wine"),
                                   ("b3", "burger fries")])

    def tearDown(self):
        clear_stem_cache()

    def test_top_terms_with_ties_by_term(self):
        """b1 reviews joined; top 2 -> pizza (higher score), then pasta before wine (tie); stem "fri" ranks first."""
        self.assertEqual(keywords_by_business(self.reviews, 1, 2),
                         {"b1": ["pizza", "pasta"], "b2": ["burger", "pizza"], "b3": ["fri", "burger"]})

    def test_min_df_and_empty_feature(self):
        """min_df 2 keeps pizza and burger only; a business with only rare terms -> empty list."""
        reviews = pd.concat([self.reviews, reviews_of([("b4", "sushi")])], ignore_index=True)
        self.assertEqual(keywords_by_business(reviews, 2, 10),
                         {"b1": ["pizza"], "b2": ["burger", "pizza"], "b3": ["burger"], "b4": []})

    def test_no_terms_gives_empty_lists(self):
        """Only stopwords and single letters, or min_df above the number of businesses -> every list empty."""
        self.assertEqual(keywords_by_business(reviews_of([("b1", "the a"), ("b2", "is it")]), 1, 10),
                         {"b1": [], "b2": []})
        self.assertEqual(keywords_by_business(self.reviews, 5, 10), {"b1": [], "b2": [], "b3": []})

    def test_one_row_per_business_in_first_appearance_order(self):
        """Reviews of b2, b1, b2 -> rows b2 (both reviews), then b1; two columns; input unchanged."""
        reviews = reviews_of([("b2", "pizza"), ("b1", "pasta"), ("b2", "wine")])
        before = reviews.copy()
        table = review_keywords(reviews, 1, 10)
        self.assertEqual(table.to_dict("list"), {"business_id": ["b2", "b1"],
                                                 "review_keywords": [["pizza", "wine"], ["pasta"]]})
        pd.testing.assert_frame_equal(reviews, before)

    def test_invalid_parameters_rejected(self):
        """min_df or top_k of 0, 1.5 or True -> ValueError."""
        for bad in [0, 1.5, True]:
            with self.assertRaises(ValueError):
                review_keywords(self.reviews, bad, 10)
            with self.assertRaises(ValueError):
                review_keywords(self.reviews, 1, bad)


if __name__ == "__main__":
    unittest.main()
