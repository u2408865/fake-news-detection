"""
experiments/compare_all.py
Phase 3/4 — Aggregate all results and produce the master comparison chart.
Reads results/all_results.csv (all models on ISOT) and generates:
  - Bar chart: F1 Macro per model
  - Bar chart: All metrics side-by-side
  - Prints the final comparison table

Run AFTER all experiment scripts have completed:
    python experiments/run_baselines.py
    python experiments/run_bilstm.py
    python experiments/run_roberta.py
    python experiments/compare_all.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


MODEL_ORDER = ["Naive Bayes", "Logistic Regression", "SVM", "BiLSTM", "RoBERTa"]
COLORS      = ["#95A5A6", "#3498DB", "#2980B9", "#E67E22", "#E74C3C"]


def load_results(csv_path: str = "results/all_results.csv") -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Results file not found: {csv_path}\n"
            "Run all experiment scripts first."
        )
    df = pd.read_csv(csv_path)
    # Filter to ISOT only for the main comparison
    isot = df[df["dataset"].str.upper() == "ISOT"].copy()
    # Sort by MODEL_ORDER
    order_map = {m: i for i, m in enumerate(MODEL_ORDER)}
    isot["order"] = isot["model"].map(order_map).fillna(99)
    isot = isot.sort_values("order").drop(columns=["order"])
    return isot


def plot_f1_comparison(df: pd.DataFrame, save_dir: str = "results"):
    """Main comparison bar chart — F1 Macro score per model."""
    os.makedirs(save_dir, exist_ok=True)
    models = df["model"].tolist()
    f1s    = df["f1_macro"].tolist()
    colors = [COLORS[MODEL_ORDER.index(m)] if m in MODEL_ORDER else "#BDC3C7" for m in models]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(models, f1s, color=colors, edgecolor="white", linewidth=0.8, width=0.6)

    # Value labels
    for bar, val in zip(bars, f1s):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.3f}", ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_ylim(0.5, 1.05)
    ax.set_ylabel("F1 Macro Score", fontsize=13)
    ax.set_title("Model Comparison — F1 Macro Score (ISOT Dataset)\nNaive Bayes → Logistic Regression → SVM → BiLSTM → RoBERTa",
                 fontsize=12)
    ax.axhline(y=0.9, color="grey", linestyle="--", linewidth=0.8, alpha=0.7)
    plt.xticks(rotation=15, ha="right", fontsize=11)
    plt.tight_layout()
    path = f"{save_dir}/model_comparison_f1.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"F1 comparison chart → {path}")


def plot_metrics_grouped(df: pd.DataFrame, save_dir: str = "results"):
    """Grouped bar chart: Accuracy / F1 / AUC side-by-side per model."""
    os.makedirs(save_dir, exist_ok=True)
    models  = df["model"].tolist()
    metrics = ["accuracy", "f1_macro", "auc_roc"]
    labels  = ["Accuracy", "F1 Macro", "AUC-ROC"]
    x       = np.arange(len(models))
    width   = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))
    metric_colors = ["#3498DB", "#E74C3C", "#2ECC71"]

    for i, (m, label, color) in enumerate(zip(metrics, labels, metric_colors)):
        vals = df[m].tolist()
        bars = ax.bar(x + i * width, vals, width, label=label, color=color, alpha=0.85)

    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Comparison — Accuracy / F1 Macro / AUC-ROC (ISOT)", fontsize=12)
    ax.set_xticks(x + width)
    ax.set_xticklabels(models, rotation=15, ha="right", fontsize=10)
    ax.set_ylim(0.5, 1.05)
    ax.legend(fontsize=11)
    ax.axhline(y=0.9, color="grey", linestyle="--", linewidth=0.8, alpha=0.5)
    plt.tight_layout()
    path = f"{save_dir}/model_comparison_all_metrics.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Grouped metrics chart → {path}")


def print_master_table(df: pd.DataFrame):
    print("\n" + "="*75)
    print("  MASTER COMPARISON TABLE — All Models on ISOT")
    print("="*75)
    cols = ["model", "accuracy", "precision", "recall", "f1_macro", "f1_fake", "f1_real", "auc_roc"]
    available = [c for c in cols if c in df.columns]
    print(df[available].to_string(index=False))
    print("="*75)

    # Save as CSV
    df[available].to_csv("results/MASTER_COMPARISON.csv", index=False)
    print("Saved → results/MASTER_COMPARISON.csv")


def main():
    print("\n" + "="*65)
    print("  Aggregating All Model Results")
    print("="*65)

    df = load_results()
    print_master_table(df)
    plot_f1_comparison(df)
    plot_metrics_grouped(df)
    print("\n[Done] All comparison charts saved to results/")


if __name__ == "__main__":
    main()
