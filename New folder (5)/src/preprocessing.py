"""
preprocessing.py
----------------
STEP 2 of the pipeline: Text Preprocessing.

Implements the core NLP preprocessing steps required by the project:
    1. Cleaning        (lowercase, remove URLs / digits / punctuation)
    2. Tokenization    (NLTK word_tokenize)
    3. Stopword removal (English from NLTK + our own Urdu list)
    4. Lemmatization   (NLTK WordNet lemmatizer)
    5. Stemming        (NLTK Porter stemmer)
"""

import math
import re
import string
from functools import lru_cache

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize

from language_resources import URDU_STOPWORDS
from utils import use_utf8_console

# ---------------------------------------------------------------------------
# NLTK data (downloaded automatically the first time)
# ---------------------------------------------------------------------------
NLTK_RESOURCES = {
    "tokenizers/punkt_tab": "punkt_tab",   # needed by word_tokenize
    "corpora/stopwords": "stopwords",       # English stopword list
    "corpora/wordnet.zip": "wordnet",       # needed by the lemmatizer (kept zipped)
}


@lru_cache(maxsize=1)
def ensure_nltk_resources():
    """Download any NLTK data package that is not installed yet (checked once)."""
    for resource_path, package_name in NLTK_RESOURCES.items():
        try:
            nltk.data.find(resource_path)
        except LookupError:
            print(f"Downloading NLTK resource: {package_name} ...")
            if not nltk.download(package_name, quiet=True):
                raise RuntimeError(
                    f"Could not download the NLTK resource '{package_name}'. "
                    "Check your internet connection and try again."
                )


# ---------------------------------------------------------------------------
# Regular expressions used for cleaning
# ---------------------------------------------------------------------------
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
# Western digits 0-9 plus Arabic-Indic and Urdu (Extended Arabic-Indic) digits
DIGIT_PATTERN = re.compile(r"[0-9٠-٩۰-۹]+")
# English punctuation + Urdu punctuation marks (full stop ۔, comma ، , etc.)
URDU_PUNCTUATION = "۔،؟؛٪٫٬“”‘’…–—«»"
PUNCTUATION_PATTERN = re.compile(
    "[" + re.escape(string.punctuation + URDU_PUNCTUATION) + "]"
)
# Invisible characters: zero-width space, text-direction marks, byte order mark
INVISIBLE_PATTERN = re.compile("[\u200b\u200e\u200f\ufeff]")
WHITESPACE_PATTERN = re.compile(r"\s+")

# Tools created once and reused (creating them is slow)
porter_stemmer = PorterStemmer()
wordnet_lemmatizer = WordNetLemmatizer()


@lru_cache(maxsize=1)
def get_english_stopwords():
    """English stopword list from NLTK (cached after the first call)."""
    ensure_nltk_resources()
    return frozenset(stopwords.words("english"))


@lru_cache(maxsize=1)
def get_all_stopwords():
    """Combined stopword set for both languages."""
    return get_english_stopwords() | URDU_STOPWORDS


# ---------------------------------------------------------------------------
# Individual preprocessing steps
# ---------------------------------------------------------------------------
def clean_text(text):
    """Lowercase the text and remove URLs, digits, punctuation and extra spaces."""
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return ""                               # missing value -> empty text
    text = str(text).lower()                    # lowercase (no effect on Urdu)
    text = INVISIBLE_PATTERN.sub("", text)      # remove invisible characters
    text = URL_PATTERN.sub(" ", text)           # remove links
    text = DIGIT_PATTERN.sub(" ", text)         # remove numbers
    text = PUNCTUATION_PATTERN.sub(" ", text)   # remove punctuation
    text = WHITESPACE_PATTERN.sub(" ", text)    # collapse spaces
    return text.strip()


def tokenize(text):
    """Split a sentence into word tokens using NLTK."""
    ensure_nltk_resources()
    return word_tokenize(text)


def remove_stopwords(tokens):
    """Remove English and Urdu stopwords from a token list."""
    all_stopwords = get_all_stopwords()
    return [token for token in tokens if token not in all_stopwords]


def lemmatize_tokens(tokens):
    """Reduce English words to their dictionary form (e.g. 'movies' -> 'movie').

    WordNet only knows English, so Urdu-script tokens are left unchanged.
    """
    ensure_nltk_resources()
    return [
        wordnet_lemmatizer.lemmatize(token) if token.isascii() else token
        for token in tokens
    ]


def stem_tokens(tokens):
    """Cut English words down to their stem (e.g. 'playing' -> 'play').

    The Porter stemmer is designed for English, so Urdu-script tokens are
    left unchanged.
    """
    return [
        porter_stemmer.stem(token) if token.isascii() else token
        for token in tokens
    ]


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------
def preprocess_text(text):
    """Run the complete pipeline and return the processed text as one string.

    clean -> tokenize -> remove stopwords -> lemmatize -> stem
    """
    tokens = tokenize(clean_text(text))
    tokens = remove_stopwords(tokens)
    tokens = lemmatize_tokens(tokens)
    tokens = stem_tokens(tokens)
    return " ".join(tokens)


def show_preprocessing_steps(text):
    """Print the output of every preprocessing step (useful for the demo/PPT)."""
    cleaned = clean_text(text)
    tokens = tokenize(cleaned)
    without_stopwords = remove_stopwords(tokens)
    lemmatized = lemmatize_tokens(without_stopwords)
    stemmed = stem_tokens(lemmatized)

    print(f"  Original text         : {text}")
    print(f"  1. Cleaned text       : {cleaned}")
    print(f"  2. Tokens             : {tokens}")
    print(f"  3. Stopwords removed  : {without_stopwords}")
    print(f"  4. Lemmatized         : {lemmatized}")
    print(f"  5. Stemmed            : {stemmed}")


if __name__ == "__main__":
    use_utf8_console()
    # Quick demo when this file is run on its own
    sample_sentences = [
        "The movies were AMAZING!!! I watched 3 of them yesterday.",
        "یہ فلم بہت اچھی تھی، میں نے اسے دو بار دیکھا۔",
    ]
    for sentence in sample_sentences:
        show_preprocessing_steps(sentence)
        print()
