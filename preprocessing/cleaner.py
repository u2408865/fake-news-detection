"""
preprocessing/cleaner.py
NLTK-based text cleaning pipeline.
Used for traditional ML baselines (LR/SVM/NB) where TF-IDF needs clean text.
RoBERTa uses RAW text — transformers handle their own tokenisation.
"""

import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Download required NLTK data on first run
for pkg in ["stopwords", "wordnet", "punkt", "punkt_tab", "omw-1.4"]:
    nltk.download(pkg, quiet=True)


class TextCleaner:
    """
    Cleans raw news text for use with TF-IDF + sklearn baselines.

    Steps:
        1. Lowercase
        2. Remove URLs, @mentions, #hashtags
        3. Remove non-alphabetic characters
        4. Tokenise
        5. Remove stopwords
        6. Lemmatise
    """

    def __init__(self, remove_stopwords: bool = True, lemmatize: bool = True):
        self.stop_words = set(stopwords.words("english")) if remove_stopwords else set()
        self.lemmatizer = WordNetLemmatizer() if lemmatize else None

    def clean(self, text: str) -> str:
        if not isinstance(text, str) or not text.strip():
            return ""

        text = text.lower()
        text = re.sub(r"http\S+|www\S+|https\S+", " ", text)   # remove URLs
        text = re.sub(r"@\w+", " ", text)                        # remove @mentions
        text = re.sub(r"#\w+", " ", text)                        # remove #hashtags
        text = re.sub(r"[^a-z\s]", " ", text)                   # keep letters only
        text = re.sub(r"\s+", " ", text).strip()                 # collapse whitespace

        tokens = word_tokenize(text)
        tokens = [t for t in tokens if len(t) > 2 and t not in self.stop_words]

        if self.lemmatizer:
            tokens = [self.lemmatizer.lemmatize(t) for t in tokens]

        return " ".join(tokens)

    def clean_batch(self, texts: list) -> list:
        """Clean a list of texts. Returns list of cleaned strings."""
        return [self.clean(t) for t in texts]
