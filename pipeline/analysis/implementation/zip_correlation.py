"""
Description:
- Rank correlation of business count and complaint count across the shared ZIP codes.
"""

import pandas as pd
from scipy.stats import spearmanr


# Function to correlate business and complaint counts by ZIP code
def zip_correlation(zip_counts):
    """
    Description:
    - Spearman rank correlation on the shared ZIP codes only, with SciPy's nominal (asymptotic) p-value.

    Input arguments:
        zip_counts (pandas.DataFrame): Result of zip_hotspots.zip_counts.

    Return:
        pandas.DataFrame: one row with columns method, zip_count, rho, p_value_nominal.
    """
    # Shared ZIP codes only; one-sided ZIP codes have a missing count
    shared = zip_counts[zip_counts["is_in_both_datasets"]]
    result = spearmanr(shared["business_count"].to_numpy(dtype=float), shared["complaint_count"].to_numpy(dtype=float))
    return pd.DataFrame([{"method": "Spearman", "zip_count": len(shared), "rho": float(result.statistic),
                          "p_value_nominal": float(result.pvalue)}])
