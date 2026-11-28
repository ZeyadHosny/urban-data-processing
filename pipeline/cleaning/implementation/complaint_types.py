"""
Description:
- Complaint-type normalization: trimming, case folding and consistent labels from a fixed label list.
"""

import math
import re
import warnings
from difflib import SequenceMatcher

import pandas as pd

LABEL_COLUMNS = ("service_name", "service_type")
LABEL_FIELDS = ("column", "label", "maps_to")
WORD_PATTERN = re.compile(r"[^\W_]+")
REPEATED_CHARACTER = re.compile(r"(.)\1+")


# Function to trim and case-fold one label
def normalize_label(value):
    """
    Description:
    - Strip spaces at both ends, then case-fold; inner spaces are untouched.

    Input arguments:
        value (str or missing): Label as read, e.g. " Pothole Repair ".

    Return:
        str or missing: normalized label, e.g. "pothole repair"; missing stays missing and an all-space value
            becomes "" (raises TypeError for any other type).
    """
    # Missing stays missing
    if value is None or value is pd.NA or (isinstance(value, float) and math.isnan(value)):
        return value
    # Reject any other non-text value
    if not isinstance(value, str):
        raise TypeError(f"Label must be text or missing, got {type(value).__name__}.")
    # Trim the ends, then case-fold
    return value.strip().casefold()


# Function to build the comparison form of a label
def cleaned_form(label):
    """
    Description:
    - Split into Unicode letter/digit words; make each word longer than 3 characters singular ("ies" -> "y",
      otherwise drop a final "s" unless the word ends in "ss", "us" or "is"); join without spaces; reduce each run
      of a repeated character to one. Used only for comparing.

    Input arguments:
        label (str): Normalized label, e.g. "pot-hole repairs".

    Return:
        str: comparison form, e.g. "potholerepair".
    """
    words = []
    # Apply the singular rules to words longer than 3 characters
    for word in WORD_PATTERN.findall(label):
        if len(word) > 3 and word.endswith("ies"):
            word = word[:-3] + "y"
        elif len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
            word = word[:-1]
        words.append(word)
    # Join the words and reduce repeated characters to one
    return REPEATED_CHARACTER.sub(r"\1", "".join(words))


# Function to score two labels
def label_similarity(first, second):
    """
    Description:
    - difflib SequenceMatcher ratio of the two comparison forms.

    Input arguments:
        first (str): Normalized label.
        second (str): Normalized label.

    Return:
        float: similarity in [0, 1].
    """
    return SequenceMatcher(None, cleaned_form(first), cleaned_form(second)).ratio()


# Function to check a similarity threshold
def check_threshold(threshold):
    """
    Description:
    - The threshold must be a finite number in (0, 1].

    Input arguments:
        threshold (float): Similarity threshold, e.g. 0.95.

    Return:
        None (raises ValueError otherwise).
    """
    # Reject a threshold outside (0, 1]
    if not (isinstance(threshold, (int, float)) and math.isfinite(threshold) and 0 < threshold <= 1):
        raise ValueError(f"Threshold must be in (0, 1], got {threshold}.")


# Function to read and check the fixed label list
def load_fixed_labels(path, threshold):
    """
    Description:
    - Read the list; a blank maps_to marks a canonical label, otherwise the label maps to that canonical label.
    - Fixed pairs of one column scoring >= threshold only raise a warning.

    Input arguments:
        path (str or Path): CSV with columns column, label, maps_to.
        threshold (float): Similarity threshold, e.g. 0.95.

    Return:
        dict: {column: {label: maps_to or ""}} for service_name and service_type (raises ValueError for a missing
            header, a missing or unknown column, a blank, duplicate or non-normalized label, a duplicate or empty
            comparison form, or a maps_to target that is not canonical in the same column).
    """
    check_threshold(threshold)
    # Read every value as text
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    # Stop if a required column is missing
    missing_fields = [field for field in LABEL_FIELDS if field not in table.columns]
    if missing_fields:
        raise ValueError(f"{path}: missing columns {missing_fields}.")
    # Both label columns must be listed, and no other
    unknown = sorted(set(table["column"]) - set(LABEL_COLUMNS))
    absent = [column for column in LABEL_COLUMNS if column not in set(table["column"])]
    if unknown or absent:
        raise ValueError(f"{path}: unknown columns {unknown}, missing columns {absent}.")

    # Check each label and store its manual target
    fixed = {column: {} for column in LABEL_COLUMNS}
    for row in table.itertuples(index=False):
        if not row.label.strip():
            raise ValueError(f"{path}: blank label in {row.column}.")
        if row.label != normalize_label(row.label) or row.maps_to != normalize_label(row.maps_to):
            raise ValueError(f"{path}: {row.label!r} is not trimmed and case-folded.")
        if row.label in fixed[row.column]:
            raise ValueError(f"{path}: {row.label!r} listed twice in {row.column}.")
        fixed[row.column][row.label] = row.maps_to

    # Check the comparison forms and manual targets of each column
    for column, labels in fixed.items():
        forms = {}
        for label, target in labels.items():
            form = cleaned_form(label)
            if not form or form in forms:
                raise ValueError(f"{path}: {column} label {label!r} has an empty or duplicate comparison form.")
            forms[form] = label
            if target and labels.get(target, None) != "":
                raise ValueError(f"{path}: {column} {label!r} maps to {target!r}, which is not canonical there.")
        # Warn about canonical labels scoring >= threshold
        canonical = [label for label, target in labels.items() if not target]
        for position, first in enumerate(canonical):
            for second in canonical[position + 1:]:
                if label_similarity(first, second) >= threshold:
                    warnings.warn(f"{column}: fixed labels {first!r} and {second!r} score >= {threshold}.")
    return fixed


# Function to decide the final label of one normalized label
def match_label(label, labels, threshold):
    """
    Description:
    - Manual maps_to first, then an exact fixed label, then the unique best canonical label scoring >= threshold.
    - A tie at the best score, a lower score or an empty comparison form keeps the label as it is (new).

    Input arguments:
        label (str): Normalized, non-blank label.
        labels (dict): {label: maps_to or ""} of the label's own column.
        threshold (float): Similarity threshold.

    Return:
        dict: final_label, how, reason, score, closest_fixed_label.
    """
    # A manual mapping comes first
    if labels.get(label):
        return {"final_label": labels[label], "how": "mapped (manual)", "reason": "manual mapping",
                "score": pd.NA, "closest_fixed_label": labels[label]}
    # A fixed label is kept
    if label in labels:
        return {"final_label": label, "how": "fixed", "reason": "exact", "score": 1.0,
                "closest_fixed_label": label}
    # Nothing to compare: kept as new
    if not cleaned_form(label):
        return {"final_label": label, "how": "new", "reason": "empty cleaned form", "score": pd.NA,
                "closest_fixed_label": pd.NA}

    # Score the label against every canonical label
    scores = {candidate: label_similarity(label, candidate) for candidate, target in labels.items() if not target}
    best = max(scores.values())
    # Every candidate with the best score
    closest = sorted(candidate for candidate, score in scores.items() if score == best)
    result = {"final_label": label, "how": "new", "score": best, "closest_fixed_label": " | ".join(closest)}
    # Kept as new if the best score is too low or tied
    if best < threshold:
        return {**result, "reason": "below threshold"}
    if len(closest) > 1:
        return {**result, "reason": "tie"}
    # Map to the unique best label
    return {**result, "final_label": closest[0], "how": "mapped", "reason": "score >= threshold"}


# Function to make the complaint-type labels consistent
def consistent_labels(requests, fixed, threshold):
    """
    Description:
    - Normalize service_name and service_type and map each label against its own column's fixed list.
    - Blanks (missing, "" or spaces only) are left for the missing-values step.

    Input arguments:
        requests (pandas.DataFrame): 311 table with service_name and service_type.
        fixed (dict): Result of load_fixed_labels.
        threshold (float): Similarity threshold, e.g. 0.95.

    Return:
        tuple: (requests with final labels, report with columns column, original_label, final_label, how, reason,
            score, closest_fixed_label, threshold, rows; ordered by column and original label, with one blank row
            last per column) (raises ValueError for an
            invalid threshold).
    """
    check_threshold(threshold)
    new_columns = {}
    report_rows = []
    # Normalize and match each label column
    for column in LABEL_COLUMNS:
        values = requests[column]
        normalized = values.map(normalize_label)
        # Blanks are left for the missing-values step
        blank = normalized.isna() | (normalized == "")
        # Decide each distinct label once
        decisions = {label: match_label(label, fixed[column], threshold) for label in pd.unique(normalized[~blank])}
        # Replace each label by its final label
        new_columns[column] = normalized.map(
            lambda label: decisions[label]["final_label"] if label in decisions else label)
        # One report row per original label
        for original, rows in values[~blank].value_counts().sort_index().items():
            report_rows.append({"column": column, "original_label": original,
                                **decisions[normalize_label(original)], "threshold": threshold, "rows": int(rows)})
        # One report row for all blanks
        report_rows.append({"column": column, "original_label": "", "final_label": "", "how": "blank",
                            "reason": "missing or blank", "score": pd.NA, "closest_fixed_label": pd.NA,
                            "threshold": threshold, "rows": int(blank.sum())})
    report = pd.DataFrame(report_rows, columns=["column", "original_label", "final_label", "how", "reason", "score",
                                                "closest_fixed_label", "threshold", "rows"])
    return requests.assign(**new_columns), report
