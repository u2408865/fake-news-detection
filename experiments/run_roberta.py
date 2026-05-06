"""
experiments/run_roberta.py
Phase 1 + 3 — Train and evaluate RoBERTa on any dataset.
Uses raw text (no NLTK cleaning — transformers handle tokenisation internally).
Appends results to results/all_results.csv.

Run:
    # Train on full ISOT
    python experiments/run_roberta.py

    # Train on ISOT with 5000 samples for quick test
    python experiments/run_roberta.py --sample 5000 --epochs 3

    # Load pre-trained weights and only evaluate (skip training)
    python experiments/run_roberta.py --eval-only --weights models/roberta_fake_news.pth
"""

import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from preprocessing.loader   import load_isot
from models.roberta_model   import RoBERTaTrainer
from evaluation.metrics     import evaluate_model, plot_training_curve, append_to_results


def main(sample_n=None, epochs=5, eval_only=False, weights=None, dataset_name="ISOT", seed=508):
    print("\n" + "="*65)
    print("  PHASE 1/3 — RoBERTa Fine-tuning")
    print("="*65)

    # ── Load data ─────────────────────────────────────────────────────────────
    df = load_isot(sample_n=sample_n, seed=seed)

    # ── Trainer setup ─────────────────────────────────────────────────────────
    config = {
        "epochs":       epochs,
        "sample_n":     None,   # sampling already done above
        "seed":         seed,
        "weights_path": weights or "models/roberta_fake_news.pth",
    }
    trainer = RoBERTaTrainer(config=config)
    trainer.prepare_data(df)

    # ── Train or load ─────────────────────────────────────────────────────────
    if eval_only:
        if not weights or not os.path.exists(weights):
            # Try default path
            default = "roberta_fake_news.pth"
            if os.path.exists(default):
                weights = default
            else:
                raise FileNotFoundError(
                    "No weights file found. Train first or pass --weights path/to/file.pth"
                )
        print(f"\n[RoBERTa] Eval-only mode. Loading weights: {weights}")
        trainer.load(weights)
        history = None
    else:
        history = trainer.train()
        trainer.save()

    # ── Full evaluation ───────────────────────────────────────────────────────
    print("\n[RoBERTa] Running full evaluation on test set...")
    y_true, y_pred, y_probs = trainer.get_predictions()

    metrics = evaluate_model(
        model_name="RoBERTa",
        y_true=y_true,
        y_pred=y_pred,
        y_probs=y_probs,
        save_dir="results",
        dataset_name=dataset_name,
    )
    append_to_results(metrics)

    # ── Training curve ────────────────────────────────────────────────────────
    if history:
        plot_training_curve(
            train_losses=history["train_loss"],
            model_name="RoBERTa",
        )

    print(f"\n[Done] RoBERTa — Accuracy: {metrics['accuracy']}  F1: {metrics['f1_macro']}  AUC: {metrics['auc_roc']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample",    type=int,  default=None)
    parser.add_argument("--epochs",    type=int,  default=5)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--weights",   type=str,  default=None)
    parser.add_argument("--dataset",   type=str,  default="ISOT")
    parser.add_argument("--seed",      type=int,  default=508)
    args = parser.parse_args()
    main(
        sample_n=args.sample,
        epochs=args.epochs,
        eval_only=args.eval_only,
        weights=args.weights,
        dataset_name=args.dataset,
        seed=args.seed,
    )
