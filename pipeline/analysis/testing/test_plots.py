"""Unit tests for analysis.plots."""
import math
import unittest

import pandas as pd

from pipeline.analysis import (plot_complaint_hexbin, plot_density_correlation, plot_group_type_shares,
                               plot_zip_correlation, plot_zip_hotspots)
from pipeline.common import hex_grid, to_local_m


# Function to build a small ZIP count table
def counts_table():
    """
    Description:
    - Three shared ZIP codes and one complaint-only ZIP code.

    Input arguments:
        None.

    Return:
        pandas.DataFrame: columns zip_code, complaint_count, business_count, is_in_both_datasets.
    """
    return pd.DataFrame({"zip_code": ["19103", "19104", "19107", "88888"],
                         "complaint_count": pd.array([30, 20, 10, 4], dtype="Int64"),
                         "business_count": pd.array([5, 9, 2, None], dtype="Int64"),
                         "is_in_both_datasets": [True, True, True, False]})


class TestPlots(unittest.TestCase):
    """Figures built from small tables."""

    def test_zip_hotspots_top_shared_zips(self):
        """Top 2 -> the 2 shared ZIP codes with the most complaints, highest at the top."""
        labels = plot_zip_hotspots(counts_table(), 2).axes[0].get_yticklabels()
        top_down = sorted(labels, key=lambda label: -label.get_position()[1])
        self.assertEqual([label.get_text() for label in top_down], ["19103", "19104"])

    def test_hexbin_regular_cells_count_every_complaint(self):
        """Five complaints -> counts sum to 5; hexagons 0.4 km wide, height 2 / sqrt(3) times the width."""
        complaints = pd.DataFrame({"latitude": [39.95, 39.95, 39.96, 39.97, 39.98],
                                   "longitude": [-75.16, -75.16, -75.15, -75.14, -75.13],
                                   "zip_code": ["19103", "19103", "19104", "19104", "19107"]})
        fig, cells = plot_complaint_hexbin(complaints, 400, 2)
        self.assertEqual(cells.sum(), 5)
        vertices = fig.axes[0].collections[0].get_paths()[0].vertices
        width, height = vertices[:, 0].max() - vertices[:, 0].min(), vertices[:, 1].max() - vertices[:, 1].min()
        self.assertAlmostEqual(width, 0.4, places=6)
        self.assertAlmostEqual(height / width, 2 / math.sqrt(3), places=6)

    def test_hexbin_labels_top_zip_codes(self):
        """19104 x 3, 19103 x 2, 19107 x 1, top 2 -> labels 19104, 19103; 19104 at its middle complaint."""
        complaints = pd.DataFrame({"latitude": [39.95, 39.96, 39.97, 39.98, 39.99, 40.00],
                                   "longitude": [-75.16, -75.15, -75.14, -75.13, -75.12, -75.11],
                                   "zip_code": ["19104", "19104", "19104", "19103", "19103", "19107"]})
        fig, _ = plot_complaint_hexbin(complaints, 400, 2)
        texts = fig.axes[0].texts
        self.assertEqual([text.get_text() for text in texts], ["19104", "19103"])
        x, y = to_local_m([39.96], [-75.15], hex_grid(complaints["latitude"], complaints["longitude"], 400))
        self.assertAlmostEqual(texts[0].get_position()[0], x[0] / 1000)
        self.assertAlmostEqual(texts[0].get_position()[1], y[0] / 1000)

    def test_zip_correlation_shared_points_only(self):
        """Three shared ZIP codes -> three points; label with rho and n, no p-value."""
        correlation = pd.DataFrame([{"method": "Spearman", "zip_count": 3, "rho": 0.5, "p_value_nominal": 0.67}])
        axes = plot_zip_correlation(counts_table(), correlation).axes[0]
        self.assertEqual(len(axes.collections[0].get_offsets()), 3)
        self.assertEqual([text.get_text() for text in axes.texts], ["Spearman ρ = 0.50, n = 3 ZIP codes"])

    def test_density_correlation_every_cell_and_zero_label(self):
        """Four cells, two without a listing -> four points, rho and zero labels (no p), symlog up to one per cell."""
        cells = pd.DataFrame({"complaint_count": [5, 3, 1, 0], "business_count": [0, 0, 2, 1],
                              "business_density_per_km2": [0.0, 0.0, 14.4, 7.2]})
        correlation = pd.DataFrame([{"method": "Spearman", "cell_width_m": 400, "cell_area_km2": 0.138564,
                                     "cell_count": 4, "rho": -0.5, "p_value_nominal": 0.5}])
        axes = plot_density_correlation(cells, correlation).axes[0]
        self.assertEqual(len(axes.collections[0].get_offsets()), 4)
        label = " ".join(text.get_text() for text in axes.texts)
        self.assertIn("Spearman ρ = -0.50, n = 4 cells", label)
        self.assertIn("2 cells with complaints but no Yelp business", label)
        self.assertNotIn("p =", label)
        self.assertEqual(axes.get_xscale(), "symlog")
        self.assertAlmostEqual(axes.xaxis.get_transform().linthresh, 1 / 0.138564)

    def test_group_heatmap_order_and_coverage(self):
        """Shares for food, shopping and a group without shown types -> given row order, groups sorted, 0.0-80.0%."""
        shares = pd.DataFrame({"category_group": ["shopping", "food", "food", "pets"],
                               "service_type": ["graffiti removal", "graffiti removal", "rubbish collection",
                                                "noise complaint"],
                               "share": [0.8, 0.4, 0.2, 1.0]})
        fig = plot_group_type_shares(shares, [("rubbish collection", 9), ("graffiti removal", 5)], 200)
        axes = fig.axes[0]
        self.assertEqual([label.get_text() for label in axes.get_yticklabels()],
                         ["rubbish collection", "graffiti removal"])
        self.assertEqual([label.get_text() for label in axes.get_xticklabels()], ["food", "pets", "shopping"])
        self.assertIn("0.0-80.0%", " ".join(text.get_text() for text in fig.texts))


if __name__ == "__main__":
    unittest.main()
