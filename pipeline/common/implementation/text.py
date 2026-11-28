"""
Description:
- Shared text preprocessing: lowercase, letter tokens, English stopwords and Porter stemming.
"""

import re

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

WORD_RUN = re.compile(r"[^\W\d_]{2,}")
STEMMER = PorterStemmer()
STEM_CACHE = {}
STEM_CACHE_SIZE = 500_000


# Function to split a text into letter words
def letter_words(text):
    """
    Description:
    - Lowercase runs of at least 2 Unicode letters (characters with str.isalpha).
    - A word-character run that also holds a Unicode number character, e.g. "²", is split at that character.

    Input arguments:
        text (str): Text, e.g. "Pizza² was GREAT".

    Return:
        list[str]: words in text order, e.g. ["pizza", "was", "great"].
    """
    words = []
    # Lowercase the text and extract candidate word runs
    for run in WORD_RUN.findall(text.lower()):
        # Keep a run made only of letters
        if run.isalpha():
            words.append(run)
        else:
            # Split the run at its number characters and keep pieces of at least 2 letters
            letters = "".join(character if character.isalpha() else " " for character in run)
            words += [word for word in letters.split() if len(word) > 1]
    return words


# Function to turn a text into stemmed tokens
def analyze(text):
    """
    Description:
    - Letter words, scikit-learn English stopwords removed, then the NLTK Porter stemmer.
    - Stems are cached per word; the cache is emptied when it reaches STEM_CACHE_SIZE words.

    Input arguments:
        text (str): Text, e.g. "The pizzas were amazing!".

    Return:
        list[str]: stems in text order, e.g. ["pizza", "amaz"].
    """
    tokens = []
    for word in letter_words(text):
        # Skip stopwords
        if word in ENGLISH_STOP_WORDS:
            continue
        # Reuse the cached stem, or stem the word and cache it
        stem = STEM_CACHE.get(word)
        if stem is None:
            # Empty the cache when it is full
            if len(STEM_CACHE) >= STEM_CACHE_SIZE:
                STEM_CACHE.clear()
            stem = STEM_CACHE[word] = STEMMER.stem(word)
        tokens.append(stem)
    return tokens


# Function to release the stem cache
def clear_stem_cache():
    """
    Description:
    - Empty the per-word stem cache.

    Input arguments:
        None.

    Return:
        None.
    """
    STEM_CACHE.clear()
