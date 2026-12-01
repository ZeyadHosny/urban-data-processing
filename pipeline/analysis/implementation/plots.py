"""
Description:
- Figures: top ZIP codes by complaints, complaint hexbin map, ZIP-level scatter and the group-by-type heatmap.
"""

import math
import textwrap

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import StrMethodFormatter

from pipeline.common import EARTH_RADIUS_M

DPI = 200
SERIES = "#257de0"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e6e6e6"
THOUSANDS = "{x:,.0f}"
BLUES = LinearSegmentedColormap.from_list("blues", [
    "#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be",
    "#1757ac", "#0f4a96", "#0e3d7e"])
HEATMAP_NOTE = ("The types were chosen as the 10 most common A-matched types in our 24 November 2026 download and "
                "kept as a fixed list. Shares are out of all complaints near each group, and a complaint can count "
                "in more than one group.")


# Function to apply the common axes style
def style_axes(ax, grid_axis):
    """
    Description:
    - Hide the top and right spines and draw a light grid behind the marks on one axis.

    Input arguments:
        ax (matplotlib.axes.Axes): Axes to style.
        grid_axis (str): "x", "y" or "both".

    Return:
        None.
    """
    # Hide the top and right frame lines
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    # Light grid behind the marks, dark labels
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_SECONDARY, labelcolor=INK)


# Function to plot the ZIP codes with the most complaints
def plot_zip_hotspots(zip_counts, top_n):
    """
    Description:
    - Horizontal bars of the top_n shared ZIP codes by complaint count (highest at the top), with their counts.

    Input arguments:
        zip_counts (pandas.DataFrame): Result of zip_hotspots.zip_counts.
        top_n (int): ZIP codes shown, e.g. 10.

    Return:
        matplotlib.figure.Figure: the figure.
    """
    # Top shared ZIP codes by complaint count
    shared = zip_counts[zip_counts["is_in_both_datasets"]]
    top = shared.head(top_n)
    fig = Figure(figsize=(7, 4.2), dpi=DPI)
    ax = fig.subplots()
    # Highest count at the top
    positions = np.arange(len(top))[::-1]
    ax.barh(positions, top["complaint_count"], height=0.6, color=SERIES)
    ax.set_yticks(positions, top["zip_code"])
    for position, count in zip(positions, top["complaint_count"]):
        ax.text(count, position, f" {count:,}", va="center", fontsize=8, color=INK_SECONDARY)
    ax.set_xlabel("Complaints (2025)", color=INK)
    ax.set_ylabel("ZIP code", color=INK)
    ax.xaxis.set_major_formatter(StrMethodFormatter(THOUSANDS))
    ax.set_title(f"ZIP codes with the most complaints (top {len(top)} of {len(shared)} shared ZIP codes)",
                 color=INK, fontsize=11)
    style_axes(ax, "x")
    fig.tight_layout()
    return fig


# Function to map complaint concentrations with hexagonal cells
def plot_complaint_hexbin(complaints, width_m):
    """
    Description:
    - Count complaints in regular hexagons width_m wide (flat side to flat side) in local metre coordinates:
      x = R cos(lat0) dlon, y = R dlat (radians), origin at the minimum latitude and longitude of the complaints,
      lat0 the midpoint of their latitude range.
    - Equal axes, linear colour scale, empty cells not drawn, no basemap; colour = complaints per cell.

    Input arguments:
        complaints (pandas.DataFrame): Complaints with latitude and longitude.
        width_m (float): Hexagon width in metres, e.g. 400.

    Return:
        tuple: (figure, complaint count of each drawn cell as a numpy array).
    """
    # Complaint points, their origin and reference latitude
    lat = complaints["latitude"].to_numpy(dtype=float)
    lon = complaints["longitude"].to_numpy(dtype=float)
    lat_min, lon_min, lat0 = lat.min(), lon.min(), (lat.min() + lat.max()) / 2
    # Local metre coordinates from the south-west corner of the complaints
    x = EARTH_RADIUS_M * math.cos(math.radians(lat0)) * np.radians(lon - lon_min)
    y = EARTH_RADIUS_M * np.radians(lat - lat_min)
    # Grid spacing of regular hexagons: width_m across, rows width_m * sqrt(3) apart in matplotlib's layout
    row_step = width_m * math.sqrt(3)
    columns, rows = max(1, math.ceil(x.max() / width_m)), max(1, math.ceil(y.max() / row_step))
    extent = (0, columns * width_m / 1000, 0, rows * row_step / 1000)

    fig = Figure(figsize=(7, 7.2), dpi=DPI)
    ax = fig.subplots()
    cells = ax.hexbin(x / 1000, y / 1000, gridsize=(columns, rows), extent=extent, mincnt=1, cmap=BLUES,
                      linewidths=0)
    ax.set_aspect("equal")
    ax.set_xlabel("km east of the origin", color=INK)
    ax.set_ylabel("km north of the origin", color=INK)
    ax.set_title(f"Complaints per hexagonal cell ({width_m:g} m wide)", color=INK, fontsize=11)
    fig.colorbar(cells, ax=ax, shrink=0.75, label="Complaints per cell")
    style_axes(ax, "both")
    note = (f"Origin: minimum latitude {lat_min:.4f}, minimum longitude {lon_min:.4f}; x scaled at latitude "
            f"{lat0:.4f}. Counts, not rates; empty cells not drawn; no basemap.")
    fig.text(0.02, 0.01, textwrap.fill(note, 110), fontsize=7, color=INK_SECONDARY)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig, cells.get_array().data


# Function to plot business count against complaint count by ZIP code
def plot_zip_correlation(zip_counts, correlation):
    """
    Description:
    - One point per shared ZIP code, with the Spearman result in the corner.

    Input arguments:
        zip_counts (pandas.DataFrame): Result of zip_hotspots.zip_counts.
        correlation (pandas.DataFrame): Result of zip_correlation.zip_correlation.

    Return:
        matplotlib.figure.Figure: the figure.
    """
    # Shared ZIP codes and the Spearman result
    shared = zip_counts[zip_counts["is_in_both_datasets"]]
    result = correlation.iloc[0]
    fig = Figure(figsize=(6.5, 4.8), dpi=DPI)
    ax = fig.subplots()
    ax.scatter(shared["business_count"], shared["complaint_count"], s=28, color=SERIES, edgecolors="white",
               linewidths=0.8)
    ax.set_xlabel("Businesses in the ZIP code", color=INK)
    ax.set_ylabel("Complaints in the ZIP code (2025)", color=INK)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(StrMethodFormatter(THOUSANDS))
    ax.set_title("Business count vs complaint count by ZIP code", color=INK, fontsize=11)
    ax.text(0.98, 0.04, f"Spearman ρ = {result['rho']:.2f}, nominal p = {result['p_value_nominal']:.3f}, "
            f"n = {result['zip_count']}", transform=ax.transAxes, ha="right", fontsize=8, color=INK_SECONDARY)
    style_axes(ax, "both")
    fig.tight_layout()
    return fig


# Function to plot the complaint-type shares of each category group
def plot_group_type_shares(shares, row_order, radius_m):
    """
    Description:
    - Heatmap of shares (%): rows = the heatmap types in the given order, columns = category groups alphabetical.
    - The caption gives the share of each group's complaints covered by the shown types.

    Input arguments:
        shares (pandas.DataFrame): Result of group_type_shares.group_type_shares.
        row_order (list[tuple]): Result of group_type_shares.heatmap_row_order.
        radius_m (float): Strategy A radius in metres, e.g. 200.

    Return:
        matplotlib.figure.Figure: the figure.
    """
    # Rows in the given order, groups alphabetical
    types = [value for value, _ in row_order]
    groups = sorted(shares["category_group"].unique())
    # Share of each shown type per group, 0 where the type was not observed near the group
    matrix = (shares.pivot(index="service_type", columns="category_group", values="share")
              .reindex(index=types, columns=groups).fillna(0) * 100)
    # Share of each group's complaints covered by the shown types (0 if none is observed)
    coverage = matrix.sum(axis=0)

    fig = Figure(figsize=(13, 6.4), dpi=DPI)
    ax = fig.subplots()
    image = ax.imshow(matrix.to_numpy(), cmap=BLUES, aspect="auto", vmin=0)
    ax.set_xticks(range(len(groups)), groups, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(types)), types, fontsize=8)
    # Cell values, light text on dark cells
    threshold = matrix.to_numpy().max() * 0.6
    for row, value_type in enumerate(types):
        for column, group in enumerate(groups):
            value = matrix.loc[value_type, group]
            ax.text(column, row, f"{value:.1f}", ha="center", va="center", fontsize=6.5,
                    color="white" if value > threshold else INK)
    ax.set_title(f"Shares of selected complaint types within {radius_m:g} m of businesses in each category group (%)",
                 color=INK, fontsize=11)
    fig.colorbar(image, ax=ax, shrink=0.8, label="Share of the group's nearby complaints (%)")
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)
    note = (f"Descriptive shares. {HEATMAP_NOTE} The shown types cover {coverage.min():.1f}-{coverage.max():.1f}% "
            "of the complaints near each group.")
    fig.text(0.02, 0.01, textwrap.fill(note, 180), fontsize=7, color=INK_SECONDARY)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig
