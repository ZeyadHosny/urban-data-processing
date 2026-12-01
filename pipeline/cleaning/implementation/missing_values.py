"""
Description:
- Missing values: rules per column (drop the row, keep missing, or impute), automatic removal of empty columns,
  and removal of reviews whose business was removed.
"""

import pandas as pd

RULE_FIELDS = ("dataset", "column", "strategy", "fill", "reason")
STRATEGIES = ("drop_row", "keep_missing", "impute")
FILLS = ("most_frequent",)
ADDRESS_COLUMNS = ("address",)


# Function to read and check the missing-value rules
def load_missing_rules(path, schemas):
    """
    Description:
    - Read one rule per column; every column of every table is listed exactly once.

    Input arguments:
        path (str or Path): CSV with columns dataset, column, strategy, fill, reason.
        schemas (dict): {dataset: list of column names before any column is dropped}.

    Return:
        dict: {dataset: {column: {"strategy", "fill", "reason"}}} (raises ValueError for a missing header, an
            unknown dataset or column, a column listed twice or not at all, an unknown strategy or fill, a fill
            without impute or impute without fill, or a blank reason).
    """
    # Read every value as text
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    # Stop if a required column is missing
    missing_fields = [field for field in RULE_FIELDS if field not in table.columns]
    if missing_fields:
        raise ValueError(f"{path}: missing columns {missing_fields}.")

    # Check and store each rule
    rules = {dataset: {} for dataset in schemas}
    for row in table.itertuples(index=False):
        if row.dataset not in schemas or row.column not in schemas[row.dataset]:
            raise ValueError(f"{path}: unknown column {row.dataset}.{row.column}.")
        if row.column in rules[row.dataset]:
            raise ValueError(f"{path}: {row.dataset}.{row.column} listed twice.")
        if row.strategy not in STRATEGIES:
            raise ValueError(f"{path}: {row.dataset}.{row.column} has unknown strategy {row.strategy!r}.")
        if (row.strategy == "impute") != (row.fill != "") or (row.fill and row.fill not in FILLS):
            raise ValueError(f"{path}: {row.dataset}.{row.column} needs fill {FILLS} exactly when imputed.")
        if not row.reason.strip():
            raise ValueError(f"{path}: {row.dataset}.{row.column} has no reason.")
        rules[row.dataset][row.column] = {"strategy": row.strategy, "fill": row.fill, "reason": row.reason}

    # Every column must have a rule
    for dataset, columns in schemas.items():
        unlisted = [column for column in columns if column not in rules[dataset]]
        if unlisted:
            raise ValueError(f"{path}: no rule for {dataset} columns {unlisted}.")
    return rules


# Function to find the missing values of one column
def missing_mask(values, column):
    """
    Description:
    - Missing means null, empty or space-only text; in address columns also text with no letter or digit.

    Input arguments:
        values (pandas.Series): Column values.
        column (str): Column name, e.g. "address".

    Return:
        pandas.Series: True where the value is missing.
    """
    # Null values are missing
    mask = values.isna()
    # In text, empty or space-only values are missing too
    if values.dtype == object or pd.api.types.is_string_dtype(values):
        text = values.map(lambda value: value if isinstance(value, str) else None) if values.dtype == object else values
        mask = mask | text.str.fullmatch(r"\s*").fillna(False).astype(bool)
        # In addresses, text without a letter or digit is missing too
        if column in ADDRESS_COLUMNS:
            mask = mask | ~text.str.contains(r"[^\W_]", regex=True).fillna(True).astype(bool)
    return mask


# Function to apply the missing-value rules to a table
def handle_missing(df, dataset, rules):
    """
    Description:
    - Count missing values; drop columns missing in every row; drop rows missing any drop_row column; impute.
    - Every missing value left in the table becomes one missing value (NA).

    Input arguments:
        df (pandas.DataFrame): Table after deduplication.
        dataset (str): Table name, e.g. "311".
        rules (dict): Result of load_missing_rules.

    Return:
        tuple: (cleaned table, report with columns table, column, missing_before, missing_after, strategy; one row
            per column that had missing values) (raises ValueError if a column to impute has no observed value, or
            a drop_row column is missing in every row).
    """
    # Find and count the missing values of each column
    masks = {column: missing_mask(df[column], column) for column in df.columns}
    missing_before = {column: int(mask.sum()) for column, mask in masks.items()}
    # Columns missing in every row are dropped
    empty_columns = [column for column, mask in masks.items() if len(df) and mask.all()]
    # A required column missing in every row stops the run instead of being dropped
    required_empty = [column for column in empty_columns if rules[dataset][column]["strategy"] == "drop_row"]
    if required_empty:
        raise ValueError(f"{dataset}: required columns missing in every row: {required_empty}.")
    # Columns whose missing values remove the row
    drop_row_columns = [column for column in df.columns
                        if column not in empty_columns and rules[dataset][column]["strategy"] == "drop_row"]
    # Rows missing any of those columns
    incomplete = pd.Series(False, index=df.index)
    for column in drop_row_columns:
        incomplete = incomplete | masks[column]

    kept_rows = ~incomplete
    kept_columns = [column for column in df.columns if column not in empty_columns]
    # Keep the remaining rows and columns; the input stays unchanged
    result = df.copy(deep=False) if kept_rows.all() and not empty_columns else df.loc[kept_rows, kept_columns]
    # Set the remaining missing values to NA, imputing where configured
    for column in kept_columns:
        if not missing_before[column]:
            continue
        values = result[column].mask(masks[column][kept_rows])
        # Impute the most frequent value; ties take the smallest
        if rules[dataset][column]["strategy"] == "impute":
            observed = values.dropna()
            if observed.empty:
                raise ValueError(f"{dataset}.{column}: no observed value to impute from.")
            counts = observed.value_counts()
            values = values.fillna(min(counts[counts == counts.max()].index))
        result[column] = values

    # One report row per column that had missing values
    report = [{"table": dataset, "column": column, "missing_before": missing_before[column],
               "missing_after": pd.NA if column in empty_columns else int(result[column].isna().sum()),
               "strategy": "drop_column" if column in empty_columns else rules[dataset][column]["strategy"]}
              for column in df.columns if missing_before[column] > 0]
    report = pd.DataFrame(report, columns=["table", "column", "missing_before", "missing_after", "strategy"])
    return result, report.astype({"missing_before": "int64", "missing_after": "Int64"})


# Function to remove reviews of removed businesses
def drop_dependent_reviews(reviews, business):
    """
    Description:
    - Keep only reviews whose business_id is still in the business table.

    Input arguments:
        reviews (pandas.DataFrame): Reviews.
        business (pandas.DataFrame): Cleaned businesses.

    Return:
        pandas.DataFrame: the reviews of kept businesses, in their original order.
    """
    return reviews[reviews["business_id"].isin(business["business_id"])]
