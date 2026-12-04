"""
Description:
- Business density and complaint frequency in equal-area hexagonal cells, and their rank correlation.
"""

import math

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy.stats import spearmanr

from pipeline.common import hex_grid, to_local_m


# Function to give the area of one hexagonal cell
def cell_area_km2(width_m):
    """
    Description:
    - Area of a regular hexagon width_m wide (flat side to flat side): sqrt(3) / 2 * width_m ** 2.

    Input arguments:
        width_m (float): Hexagon width in metres, e.g. 400 (gives 0.13856 km2).

    Return:
        float: area in square kilometres.
    """
    return math.sqrt(3) / 2 * width_m ** 2 / 1_000_000


# Function to count points in every cell of a grid
def hex_counts(lat, lon, grid):
    """
    Description:
    - Points per cell for every cell of the grid, empty cells included, counted with Matplotlib's hexbin (the
      same cell assignment as the complaint map).

    Input arguments:
        lat (array-like): Latitudes in degrees.
        lon (array-like): Longitudes in degrees, same length.
        grid (dict): Grid from hex_grid.

    Return:
        tuple: (cell centres as an (n, 2) array in metres, points per cell as an int64 array).
    """
    x, y = to_local_m(lat, lon, grid)
    ax = Figure().subplots()
    cells = ax.hexbin(x, y, gridsize=(grid["columns"], grid["rows"]), extent=grid["extent_m"], mincnt=0)
    return np.asarray(cells.get_offsets(), dtype=float), np.asarray(cells.get_array(), dtype=float).astype("int64")


# Function to count complaints and businesses per cell
def cell_counts(complaints, businesses, width_m):
    """
    Description:
    - One grid of hexagons width_m wide over every complaint and business (origin and extent from both tables).
    - Keeps the cells with at least one complaint or business; cells with neither are left out.
    - business_density_per_km2 = businesses in the cell / cell area; complaint_count is the complaint frequency.

    Input arguments:
        complaints (pandas.DataFrame): Complaints with latitude and longitude.
        businesses (pandas.DataFrame): Businesses with latitude and longitude.
        width_m (float): Hexagon width in metres, e.g. 400.

    Return:
        pandas.DataFrame: columns x_m, y_m (cell centre, metres from the origin), complaint_count, business_count,
            business_density_per_km2; in grid order (raises ValueError if a point is not counted exactly once).
    """
    # One grid over both tables
    lat = np.concatenate([complaints["latitude"].to_numpy(dtype=float), businesses["latitude"].to_numpy(dtype=float)])
    lon = np.concatenate([complaints["longitude"].to_numpy(dtype=float),
                          businesses["longitude"].to_numpy(dtype=float)])
    grid = hex_grid(lat, lon, width_m)
    # Points per cell for each table, cells aligned by their centres
    centres, complaint_cells = hex_counts(complaints["latitude"], complaints["longitude"], grid)
    business_centres, business_cells = hex_counts(businesses["latitude"], businesses["longitude"], grid)
    if not np.array_equal(centres, business_centres):
        raise ValueError("Complaint and business cells differ.")
    # Every point counted exactly once
    if complaint_cells.sum() != len(complaints) or business_cells.sum() != len(businesses):
        raise ValueError("Not every complaint and business was counted once.")

    # Cells with at least one complaint or business
    table = pd.DataFrame({"x_m": centres[:, 0], "y_m": centres[:, 1], "complaint_count": complaint_cells,
                          "business_count": business_cells})
    table = table[(table["complaint_count"] > 0) | (table["business_count"] > 0)].reset_index(drop=True)
    table["business_density_per_km2"] = table["business_count"] / cell_area_km2(width_m)
    return table


# Function to correlate business density and complaint frequency by cell
def density_correlation(cells, width_m):
    """
    Description:
    - Spearman rank correlation of business density and complaint count over the cells, with SciPy's nominal
      (asymptotic) p-value; neighbouring cells are not independent, so the p-value is not spatially adjusted.

    Input arguments:
        cells (pandas.DataFrame): Result of cell_counts.
        width_m (float): Hexagon width in metres used by cell_counts, e.g. 400.

    Return:
        pandas.DataFrame: one row with columns method, cell_width_m, cell_area_km2, cell_count, complaint_only_cells,
            business_only_cells, complaints, businesses, rho, p_value_nominal.
    """
    complaints, businesses = cells["complaint_count"], cells["business_count"]
    result = spearmanr(cells["business_density_per_km2"].to_numpy(dtype=float), complaints.to_numpy(dtype=float))
    return pd.DataFrame([{"method": "Spearman", "cell_width_m": width_m, "cell_area_km2": cell_area_km2(width_m),
                          "cell_count": len(cells),
                          "complaint_only_cells": int(((complaints > 0) & (businesses == 0)).sum()),
                          "business_only_cells": int(((complaints == 0) & (businesses > 0)).sum()),
                          "complaints": int(complaints.sum()), "businesses": int(businesses.sum()),
                          "rho": float(result.statistic), "p_value_nominal": float(result.pvalue)}])
