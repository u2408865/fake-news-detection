"""
models/baselines.py
Tier 1 — Traditional ML baselines using TF-IDF + sklearn classifiers.
All wrapped in Pipeline so fit/predict/predict_proba work identically.
"""

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.calibration import CalibratedClassifierCV

# ── Shared TF-IDF config ──────────────────────────────────────────────────────
# unigrams + bigrams, log-TF normalisation, max 50K features
TFIDF_CONFIG = dict(
    max_features=50_000,
    ngram_range=(1, 2),
    sublinear_tf=True,      # replaces TF with 1+log(TF)
    strip_accents="unicode",
    analyzer="word",
    min_df=2,               # ignore terms appearing in fewer than 2 docs
)


def get_baseline_models() -> dict:
    """
    Returns an ordered dict of {model_name: sklearn_pipeline}.
    Each pipeline accepts raw (cleaned) text strings and outputs
    .predict() and .predict_proba() — required for AUC-ROC.

    Models (weakest → strongest):
        1. Naive Bayes        — fast probabilistic baseline
        2. Logistic Regression — strong linear baseline
        3. SVM (LinearSVC)    — typically best traditional model for text
    """
    return {
        "Naive Bayes": Pipeline([
            ("tfidf", TfidfVectorizer(**TFIDF_CONFIG)),
            ("clf",   MultinomialNB(alpha=0.1)),
            # MultinomialNB supports predict_proba natively
        ]),

        "Logistic Regression": Pipeline([
            ("tfidf", TfidfVectorizer(**TFIDF_CONFIG)),
            ("clf",   LogisticRegression(
                max_iter=1000,
                C=1.0,
                solver="lbfgs",
            )),
        ]),

        "SVM": Pipeline([
            ("tfidf", TfidfVectorizer(**TFIDF_CONFIG)),
            # LinearSVC has no predict_proba → wrap with CalibratedClassifierCV
            ("clf",   CalibratedClassifierCV(
                LinearSVC(max_iter=2000, C=0.5),
                cv=3,
            )),
        ]),
    }
