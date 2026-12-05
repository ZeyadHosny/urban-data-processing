"""
Description:
- Figures: top ZIP codes by complaints, complaint hexbin map, ZIP-level scatter, cell-level density scatter and
  the group-by-type heatmap.
"""

import textwrap

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import NullLocator, StrMethodFormatter

from pipeline.common import hex_grid, to_local_m

DPI = 200
SERIES = "#257de0"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e6e6e6"
THOUSANDS = "{x:,.0f}"
BLUES = LinearSegmentedColormap.from_list("blues", [
    "#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be",
    "#1757ac", "#0f4a96", "#0e3d7e"])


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
def plot_complaint_hexbin(complaints, width_m, label_top):
    """
    Description:
    - Count complaints in regular hexagons width_m wide (flat side to flat side) in local metre coordinates:
      x = R cos(lat0) dlon, y = R dlat (radians), origin at the minimum latitude and longitude of the complaints
      (their south-west corner), lat0 the midpoint of their latitude range.
    - Equal axes, linear colour scale, empty cells not drawn, no basemap; colour = complaints per cell.
    - The label_top ZIP codes with the most complaints are labelled at the median point of their complaints.

    Input arguments:
        complaints (pandas.DataFrame): Complaints with latitude, longitude and zip_code.
        width_m (float): Hexagon width in metres, e.g. 400.
        label_top (int): ZIP codes labelled, e.g. 5.

    Return:
        tuple: (figure, complaint count of each drawn cell as a numpy array).
    """
    # Hexagonal grid over the complaints and their local metre coordinates
    grid = hex_grid(complaints["latitude"], complaints["longitude"], width_m)
    x, y = to_local_m(complaints["latitude"], complaints["longitude"], grid)
    extent = tuple(value / 1000 for value in grid["extent_m"])

    fig = Figure(figsize=(7, 7.2), dpi=DPI)
    ax = fig.subplots()
    cells = ax.hexbin(x / 1000, y / 1000, gridsize=(grid["columns"], grid["rows"]), extent=extent, mincnt=1,
                      cmap=BLUES, linewidths=0)
    # ZIP codes with the most complaints (ties by ZIP code), each at the median point of its complaints
    counts = complaints["zip_code"].value_counts()
    top = sorted(counts.index, key=lambda code: (-counts[code], str(code)))[:label_top]
    for code in top:
        rows = (complaints["zip_code"] == code).to_numpy()
        ax.text(np.median(x[rows]) / 1000, np.median(y[rows]) / 1000, str(code), ha="center", va="center",
                fontsize=8, fontweight="bold", color=INK,
                bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "none", "alpha": 0.85})
    ax.set_aspect("equal")
    ax.set_xlabel("km east of the south-west corner", color=INK)
    ax.set_ylabel("km north of the south-west corner", color=INK)
    ax.set_title(f"Complaints per hexagonal cell ({width_m:g} m wide)", color=INK, fontsize=11)
    fig.colorbar(cells, ax=ax, shrink=0.75, label="Complaints per cell")
    style_axes(ax, "both")
    note = (f"White = no complaints. Labels: the {len(top)} ZIP codes with the most complaints, at the median point "
            "of their complaints.")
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
    ax.text(0.98, 0.04, f"Spearman ρ = {result['rho']:.2f}, n = {result['zip_count']} ZIP codes",
            transform=ax.transAxes, ha="right", fontsize=8, color=INK_SECONDARY)
    style_axes(ax, "both")
    fig.tight_layout()
    return fig


# Function to plot business density against complaint frequency by hexagonal cell
def plot_density_correlation(cells, correlation):
    """
    Description:
    - One small translucent point per cell (no jitter); the Spearman result in the corner, above the highest point.
    - x on a symmetric log scale: linear from 0 to one business per cell, logarithmic above, so 0 stays visible.
    - The cells with complaints but no Yelp business (density 0) are counted in a label, since their points overlap.

    Input arguments:
        cells (pandas.DataFrame): Result of cell_density.cell_counts.
        correlation (pandas.DataFrame): Result of cell_density.density_correlation.

    Return:
        matplotlib.figure.Figure: the figure.
    """
    result = correlation.iloc[0]
    no_business = int((cells["business_count"] == 0).sum())
    fig = Figure(figsize=(6.5, 4.8), dpi=DPI)
    ax = fig.subplots()
    ax.scatter(cells["business_density_per_km2"], cells["complaint_count"], s=9, color=SERIES, alpha=0.35,
               linewidths=0)
    # Symmetric log x axis; the linear part ends at one business per cell
    one_per_cell = 1 / result["cell_area_km2"]
    ax.set_xscale("symlog", linthresh=one_per_cell, linscale=0.5)
    ax.set_xlim(left=-2)
    ax.set_xticks([0, 10, 100, 1000])
    ax.xaxis.set_minor_locator(NullLocator())
    # Headroom above the highest point for the result label
    ax.set_ylim(top=max(1.0, float(cells["complaint_count"].max())) * 1.3)
    ax.set_xlabel(f"Yelp businesses per km² in the cell (log scale; {one_per_cell:.1f} = 1 business)", color=INK)
    ax.set_ylabel("Recorded complaints per cell (2025)", color=INK)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(StrMethodFormatter(THOUSANDS))
    ax.set_title(f"Business density vs complaint frequency ({result['cell_width_m']:g} m hexagonal cells)",
                 color=INK, fontsize=11)
    # Spearman result and the number of cells without a listing
    ax.text(0.98, 0.96, f"Spearman ρ = {result['rho']:.2f}, n = {result['cell_count']:,} cells\n"
            f"{no_business:,} cells with complaints but no Yelp business", transform=ax.transAxes, ha="right",
            va="top", fontsize=8, color=INK_SECONDARY)
    style_axes(ax, "both")
    note = "Only cells with at least one complaint or Yelp listing."
    fig.text(0.02, 0.01, textwrap.fill(note, 110), fontsize=7, color=INK_SECONDARY)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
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
    note = (f"Descriptive. Each complaint counts once per group; groups overlap. Share = complaints of the type ÷ all "
            f"complaints within {radius_m:g} m of the group. Rows: {len(types)} fixed types, the most common "
            f"A-matched types in our download, covering {coverage.min():.1f}-{coverage.max():.1f}% of each group's "
            "complaints.")
    fig.text(0.02, 0.01, textwrap.fill(note, 180), fontsize=7, color=INK_SECONDARY)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig
