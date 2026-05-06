"""
experiments/run_baselines.py
Phase 3 — Train and evaluate all sklearn baselines (NB, LR, SVM) on ISOT.
Cleaned text via NLTK pipeline → TF-IDF → classifier.
Appends results to results/all_results.csv.

Run:
    python experiments/run_baselines.py
    python experiments/run_baselines.py --sample 10000
"""

import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.model_selection import train_test_split

from preprocessing.loader  import load_isot
from preprocessing.cleaner import TextCleaner
from models.baselines       import get_baseline_models
from evaluation.metrics     import evaluate_model, append_to_results


def main(sample_n=None, dataset="isot", seed=508):
    print("\n" + "="*65)
    print("  PHASE 3 — Baseline Models (NB / LR / SVM)")
    print("="*65)

    # ── Load data ─────────────────────────────────────────────────────────────
    df = load_isot(sample_n=sample_n, seed=seed)

    # ── Clean text (NLTK pipeline) ────────────────────────────────────────────
    print("\n[Preprocessing] Cleaning text with NLTK pipeline...")
    cleaner = TextCleaner(remove_stopwords=True, lemmatize=True)
    df["text_clean"] = cleaner.clean_batch(df["text"].tolist())

    # ── Train/test split ──────────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        df["text_clean"], df["label"],
        test_size=0.2,
        random_state=seed,
        stratify=df["label"],
    )
    print(f"\nTrain: {len(X_train)}  |  Test: {len(X_test)}")

    # ── Train + eval each model ───────────────────────────────────────────────
    all_results = []
    for name, pipeline in get_baseline_models().items():
        print(f"\n[Training] {name}...")
        pipeline.fit(X_train, y_train)

        y_pred  = pipeline.predict(X_test)
        y_probs = pipeline.predict_proba(X_test)[:, 1]

        metrics = evaluate_model(
            model_name=name,
            y_true=y_test,
            y_pred=y_pred,
            y_probs=y_probs,
            save_dir="results",
            dataset_name=dataset.upper(),
        )
        append_to_results(metrics)
        all_results.append(metrics)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "="*65)
    print("  BASELINE RESULTS SUMMARY")
    print("="*65)
    print(f"{'Model':<25} {'Accuracy':>9} {'F1 Macro':>9} {'AUC-ROC':>9}")
    print("-"*55)
    for r in all_results:
        print(f"{r['model']:<25} {r['accuracy']:>9.4f} {r['f1_macro']:>9.4f} {r['auc_roc']:>9.4f}")
    print("="*65)
    print("\nAll charts saved to results/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=None,
                        help="Number of samples to use (default: full dataset)")
    parser.add_argument("--seed", type=int, default=508)
    args = parser.parse_args()
    main(sample_n=args.sample, seed=args.seed)
