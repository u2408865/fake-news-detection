"""
evaluation/metrics.py
Full evaluation suite used by ALL models — baselines, BiLSTM, and RoBERTa.
Every model pipes through evaluate_model() so results are directly comparable.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    RocCurveDisplay,
)

# ── Colour palette (consistent across all plots) ──────────────────────────────
PALETTE = {"fake": "#E74C3C", "real": "#2ECC71", "main": "#3498DB", "bg": "#F8F9FA"}


def evaluate_model(
    model_name: str,
    y_true,
    y_pred,
    y_probs,
    save_dir: str = "results",
    dataset_name: str = "ISOT",
) -> dict:
    """
    Compute full metrics and save plots for one model.

    Args:
        model_name  : display name, e.g. "Logistic Regression" or "RoBERTa"
        y_true      : ground-truth labels (numpy array or list)
        y_pred      : binary predictions (0/1)
        y_probs     : predicted probabilities for class=1 (float, 0–1)
        save_dir    : root results directory
        dataset_name: which dataset was used (for plot titles)

    Returns:
        dict with all metrics
    """
    y_true  = np.array(y_true).astype(int)
    y_pred  = np.array(y_pred).astype(int)
    y_probs = np.array(y_probs).astype(float)

    metrics = {
        "model":       model_name,
        "dataset":     dataset_name,
        "accuracy":    round(accuracy_score(y_true, y_pred), 4),
        "precision":   round(precision_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "recall":      round(recall_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "f1_macro":    round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "f1_fake":     round(f1_score(y_true, y_pred, pos_label=0, zero_division=0), 4),
        "f1_real":     round(f1_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
        "auc_roc":     round(roc_auc_score(y_true, y_probs), 4),
    }

    # ── Console output ────────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print(f"  {model_name}  |  Dataset: {dataset_name}")
    print("="*65)
    print(classification_report(y_true, y_pred,
                                target_names=["Fake (0)", "Real (1)"],
                                zero_division=0))
    print(f"  AUC-ROC  : {metrics['auc_roc']}")
    print(f"  F1 Macro : {metrics['f1_macro']}")
    print("="*65)

    safe_name = model_name.replace(" ", "_").replace("/", "-")

    # ── Confusion matrix ─────────────────────────────────────────────────────
    os.makedirs(f"{save_dir}/confusion_matrices", exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Fake", "Real"],
        yticklabels=["Fake", "Real"],
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix\n{model_name} — {dataset_name}", fontsize=11)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    cm_path = f"{save_dir}/confusion_matrices/{safe_name}_{dataset_name}_cm.png"
    plt.savefig(cm_path, dpi=150)
    plt.close()

    # ── ROC curve ────────────────────────────────────────────────────────────
    os.makedirs(f"{save_dir}/roc_curves", exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_predictions(
        y_true, y_probs,
        name=f"{model_name} (AUC={metrics['auc_roc']:.3f})",
        ax=ax,
        color=PALETTE["main"],
    )
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Random")
    ax.set_title(f"ROC Curve — {model_name}\nDataset: {dataset_name}", fontsize=11)
    ax.legend(fontsize=9)
    plt.tight_layout()
    roc_path = f"{save_dir}/roc_curves/{safe_name}_{dataset_name}_roc.png"
    plt.savefig(roc_path, dpi=150)
    plt.close()

    metrics["cm_path"]  = cm_path
    metrics["roc_path"] = roc_path
    return metrics


def plot_training_curve(
    train_losses: list,
    val_losses: list = None,
    model_name: str = "Model",
    save_dir: str = "results/training_curves",
) -> str:
    """Save a training loss curve. Optionally overlays validation loss."""
    os.makedirs(save_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    epochs = range(1, len(train_losses) + 1)
    ax.plot(epochs, train_losses, marker="o", label="Train Loss", color=PALETTE["main"])
    if val_losses:
        ax.plot(epochs, val_losses, marker="s", label="Val Loss",
                color=PALETTE["fake"], linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(f"Training Loss — {model_name}")
    ax.legend()
    plt.tight_layout()
    safe_name = model_name.replace(" ", "_")
    path = f"{save_dir}/{safe_name}_loss.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Training curve saved → {path}")
    return path


def append_to_results(metrics: dict, csv_path: str = "results/all_results.csv"):
    """Append a metrics dict to the master results CSV."""
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    row = pd.DataFrame([metrics])
    if os.path.exists(csv_path):
        existing = pd.read_csv(csv_path)
        # Overwrite if same model+dataset combo exists
        mask = (existing["model"] == metrics["model"]) & (existing["dataset"] == metrics["dataset"])
        existing = existing[~mask]
        row = pd.concat([existing, row], ignore_index=True)
    row.to_csv(csv_path, index=False)
    print(f"Results saved → {csv_path}")
