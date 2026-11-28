"""
Description:
- Business category normalization: string matching of labels (A) and broad groups derived from the data (G).
"""

import warnings
from difflib import SequenceMatcher

from pipeline.cleaning import check_threshold


# Function to split a categories value into labels
def category_labels(value):
    """
    Description:
    - Split on commas, strip and case-fold each label; empty pieces are dropped and a repeated label is kept once,
      at its first position.

    Input arguments:
        value (str): Categories as stored, e.g. "Pizza, Restaurants".

    Return:
        list[str]: labels in first-occurrence order, e.g. ["pizza", "restaurants"].
    """
    labels = []
    for piece in value.split(","):
        # Trim and case-fold the label
        label = piece.strip().casefold()
        # Skip empty pieces and labels already listed
        if label and label not in labels:
            labels.append(label)
    return labels


# Function to find the label pairs that qualify for a merge
def similar_pairs(counts, threshold):
    """
    Description:
    - difflib SequenceMatcher ratio of every pair of distinct labels, the alphabetically first label as the first
      sequence; the quicker upper bounds are checked first (same result, less time).
    - In a pair scoring >= threshold, the label of fewer businesses maps to the other; with equal counts the
      alphabetically later label maps to the earlier one.

    Input arguments:
        counts (dict): {label: number of businesses}.
        threshold (float): Similarity threshold, e.g. 0.95.

    Return:
        list[tuple]: (source label, target label) pairs.
    """
    labels = sorted(counts)
    pairs = []
    matcher = SequenceMatcher(None)
    # Check upper bounds before the exact similarity ratio
    scores = (matcher.real_quick_ratio, matcher.quick_ratio, matcher.ratio)
    for position, second in enumerate(labels):
        matcher.set_seq2(second)
        # Compare with every alphabetically earlier label
        for first in labels[:position]:
            matcher.set_seq1(first)
            if all(score() >= threshold for score in scores):
                # Map the rarer label to the more frequent one (ties: alphabetical first)
                pairs.append((first, second) if counts[first] < counts[second] else (second, first))
    return pairs


# Function to keep the merges of components with one target
def safe_merges(pairs):
    """
    Description:
    - Group the pairs into connected components; a component merges only if it has one target that is not also a
      source. Any other component is ambiguous or chained: a warning names it and nothing in it changes.

    Input arguments:
        pairs (list[tuple]): (source label, target label) pairs.

    Return:
        dict: {source label: target label}.
    """
    # Link each label to the labels it pairs with, in both directions
    neighbours = {}
    for source, target in pairs:
        neighbours.setdefault(source, set()).add(target)
        neighbours.setdefault(target, set()).add(source)
    merges, seen = {}, set()
    for start in sorted(neighbours):
        if start in seen:
            continue
        # Collect every label connected to this one
        component, queue = set(), [start]
        while queue:
            label = queue.pop()
            if label not in component:
                component.add(label)
                queue.extend(neighbours[label] - component)
        seen |= component
        links = [(source, target) for source, target in pairs if source in component]
        targets = {target for _, target in links}
        # Merge only into one target that is not itself merged elsewhere
        if len(targets) == 1 and not targets & {source for source, _ in links}:
            merges.update(links)
        else:
            warnings.warn(f"Categories not merged (ambiguous or chained): {sorted(component)}.")
    return merges


# Function to normalize the category labels by string matching (A)
def normalize_categories(business, threshold):
    """
    Description:
    - Split, strip and case-fold the labels; count distinct businesses per label before any merge.
    - Merge labels scoring >= threshold (less frequent into more frequent); ambiguous or chained components stay
      unchanged.
    - Return a copy with categories rewritten: lowercase labels joined by ", ", first-occurrence order, duplicates
      removed.

    Input arguments:
        business (pandas.DataFrame): Cleaned businesses with categories (text).
        threshold (float): Similarity threshold, e.g. 0.95.

    Return:
        tuple: (businesses with normalized categories, {merged label: target label}) (raises ValueError for an
            invalid threshold).
    """
    check_threshold(threshold)
    # Split the labels of each business
    label_lists = [category_labels(value) for value in business["categories"]]
    # Count the businesses of each label
    counts = {}
    for labels in label_lists:
        for label in labels:
            counts[label] = counts.get(label, 0) + 1
    # Select unambiguous label merges
    merges = safe_merges(similar_pairs(counts, threshold))
    normalized = []
    for labels in label_lists:
        final = []
        for label in labels:
            # Replace a merged label by its target and keep each label once
            target = merges.get(label, label)
            if target not in final:
                final.append(target)
        normalized.append(", ".join(final))
    return business.assign(categories=normalized), merges


# Function to add the broad category groups of each business (G)
def category_groups(business):
    """
    Description:
    - A label is broad unless another label of strictly more businesses appears in every business that has it.
    - Labels with the same businesses stay separate unless a more frequent label contains them.
    - New column category_groups: the business's own broad labels, sorted; a business can have several.

    Input arguments:
        business (pandas.DataFrame): Businesses with normalized categories.

    Return:
        pandas.DataFrame: businesses with the new column category_groups (list of labels).
    """
    # Collect each business's unique labels
    label_sets = [set(category_labels(value)) for value in business["categories"]]
    # Map each label to its business row positions
    members = {}
    for position, labels in enumerate(label_sets):
        for label in labels:
            members.setdefault(label, []).append(position)
    broad = set()
    for label, positions in members.items():
        # Find labels shared by all businesses with this label
        shared = set.intersection(*(label_sets[position] for position in positions))
        # Mark the label broad unless a shared label has more businesses
        if not any(len(members[other]) > len(positions) for other in shared):
            broad.add(label)
    # Each business keeps its own broad labels, sorted
    return business.assign(category_groups=[sorted(labels & broad) for labels in label_sets])
