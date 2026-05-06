"""
evaluation/cross_domain.py
Phase 4 — Cross-domain evaluation (Objective 2: "various media platforms").
Loads a trained RoBERTa model and evaluates it on a DIFFERENT dataset
without any retraining — this tests real-world platform generalisation.

Experiments:
    Train: ISOT (news articles)  → Test: LIAR (political claims/social media)
    Train: ISOT (news articles)  → Test: GossipCop (entertainment media)

Run:
    python evaluation/cross_domain.py
    python evaluation/cross_domain.py --weights models/roberta_fake_news.pth
"""

import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from models.roberta_model import RoBERTaTrainer, NewsDataset
from preprocessing.loader import load_liar, load_gossipcop
from evaluation.metrics   import evaluate_model, append_to_results


def run_cross_domain(
    trainer: RoBERTaTrainer,
    test_df: pd.DataFrame,
    experiment_name: str,
) -> dict:
    """
    Evaluate trainer's loaded model on test_df without retraining.
    test_df must have 'text' and 'label' columns.
    """
    print(f"\n[Cross-Domain] Evaluating on: {experiment_name}")
    texts  = test_df["text"].tolist()
    labels = test_df["label"].tolist()

    # Build a temporary test loader
    ds     = NewsDataset(texts, labels, trainer.tokenizer, trainer.cfg["max_len"])
    loader = DataLoader(ds, batch_size=trainer.cfg["batch_size"] * 2, shuffle=False, num_workers=2)

    trainer.model.eval()
    all_probs = []

    with torch.no_grad():
        for batch in loader:
            input_ids      = batch["input_ids"].to(trainer.device)
            attention_mask = batch["attention_mask"].to(trainer.device)
            logits = trainer.model(input_ids=input_ids,
                                   attention_mask=attention_mask).logits.squeeze()
            probs  = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs.tolist() if probs.ndim > 0 else [probs.item()])

    y_true  = np.array(labels).astype(int)
    y_probs = np.array(all_probs)
    y_pred  = (y_probs >= 0.5).astype(int)

    metrics = evaluate_model(
        model_name=f"RoBERTa → {experiment_name}",
        y_true=y_true,
        y_pred=y_pred,
        y_probs=y_probs,
        save_dir="results",
        dataset_name=experiment_name,
    )
    metrics["train_data"] = "ISOT"
    metrics["test_data"]  = experiment_name
    append_to_results(metrics, csv_path="results/cross_domain_results.csv")
    return metrics


def plot_cross_domain_summary(results: list, save_dir: str = "results"):
    """Bar chart comparing ISOT in-domain vs cross-domain F1 scores."""
    os.makedirs(save_dir, exist_ok=True)
    names  = [r["dataset"] for r in results]
    f1s    = [r["f1_macro"] for r in results]
    colors = ["#3498DB"] + ["#E74C3C"] * (len(results) - 1)  # first = in-domain

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(names, f1s, color=colors, edgecolor="white", linewidth=0.8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1 Macro Score", fontsize=12)
    ax.set_title("RoBERTa — In-Domain vs Cross-Domain Performance\n(Trained on ISOT)", fontsize=12)
    ax.axhline(y=0.8, color="grey", linestyle="--", linewidth=0.8, label="0.8 reference")

    # Add value labels on bars
    for bar, val in zip(bars, f1s):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.legend(fontsize=9)
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    path = f"{save_dir}/cross_domain_comparison.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Cross-domain chart saved → {path}")


def main(weights: str = None, sample_n: int = 2000, seed: int = 508):
    print("\n" + "="*65)
    print("  PHASE 4 — Cross-Domain Evaluation")
    print("  Train: ISOT  →  Test: LIAR + GossipCop")
    print("="*65)

    # ── Load trained RoBERTa ──────────────────────────────────────────────────
    weights_path = weights or "models/roberta_fake_news.pth"
    if not os.path.exists(weights_path):
        # Try legacy location
        legacy = "roberta_fake_news.pth"
        if os.path.exists(legacy):
            weights_path = legacy
        else:
            raise FileNotFoundError(
                f"No weights found at {weights_path}. "
                "Run experiments/run_roberta.py first."
            )

    trainer = RoBERTaTrainer()
    trainer.load(weights_path)

    all_results = []

    # ── ISOT in-domain baseline (for comparison chart) ────────────────────────
    # We load the ISOT test split that was used during training if available,
    # otherwise note that in-domain result is in results/all_results.csv
    try:
        from preprocessing.loader import load_isot
        isot_df = load_isot(sample_n=sample_n, seed=seed)
        from sklearn.model_selection import train_test_split
        _, isot_test = train_test_split(isot_df, test_size=0.2, random_state=seed,
                                         stratify=isot_df["label"])
        r = run_cross_domain(trainer, isot_test, "ISOT (in-domain)")
        all_results.append(r)
    except Exception as e:
        print(f"[Warning] Could not load ISOT for comparison: {e}")

    # ── LIAR ──────────────────────────────────────────────────────────────────
    try:
        liar_df = load_liar(seed=seed)
        if sample_n:
            liar_df = liar_df.sample(n=min(sample_n, len(liar_df)), random_state=seed)
        r = run_cross_domain(trainer, liar_df, "LIAR (political claims)")
        all_results.append(r)
    except FileNotFoundError as e:
        print(f"[Skip] LIAR not available: {e}")

    # ── GossipCop ─────────────────────────────────────────────────────────────
    try:
        gcop_df = load_gossipcop(seed=seed)
        if sample_n:
            gcop_df = gcop_df.sample(n=min(sample_n, len(gcop_df)), random_state=seed)
        r = run_cross_domain(trainer, gcop_df, "GossipCop (entertainment)")
        all_results.append(r)
    except FileNotFoundError as e:
        print(f"[Skip] GossipCop not available: {e}")

    # ── Summary ───────────────────────────────────────────────────────────────
    if all_results:
        plot_cross_domain_summary(all_results)
        print("\n" + "="*65)
        print("  CROSS-DOMAIN SUMMARY")
        print("="*65)
        print(f"{'Dataset':<30} {'F1 Macro':>9} {'AUC-ROC':>9} {'Accuracy':>9}")
        print("-"*60)
        for r in all_results:
            print(f"{r['dataset']:<30} {r['f1_macro']:>9.4f} {r['auc_roc']:>9.4f} {r['accuracy']:>9.4f}")
        print("="*65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default=None)
    parser.add_argument("--sample",  type=int, default=2000,
                        help="Samples per cross-domain test set (default 2000 for speed)")
    parser.add_argument("--seed",    type=int, default=508)
    args = parser.parse_args()
    main(weights=args.weights, sample_n=args.sample, seed=args.seed)
