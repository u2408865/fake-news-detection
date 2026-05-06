"""
experiments/run_bilstm.py
Phase 3 — Train and evaluate the BiLSTM model on ISOT.
Uses cleaned text → custom vocabulary → packed sequence BiLSTM.
Appends results to results/all_results.csv.

Run:
    python experiments/run_bilstm.py
    python experiments/run_bilstm.py --epochs 10 --sample 20000
"""

import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from preprocessing.loader  import load_isot
from preprocessing.cleaner import TextCleaner
from models.bilstm          import BiLSTMClassifier, BiLSTMDataset, build_vocab
from evaluation.metrics     import evaluate_model, plot_training_curve, append_to_results


def train_epoch(model, loader, optimizer, loss_fn, device, scaler):
    model.train()
    losses = []
    for token_ids, lengths, labels in tqdm(loader, desc="  Training", leave=False):
        optimizer.zero_grad()
        token_ids = token_ids.to(device)
        lengths   = lengths.to(device)
        labels    = labels.to(device)

        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            logits = model(token_ids, lengths)
            loss   = loss_fn(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        losses.append(loss.item())
    return float(np.mean(losses))


def get_predictions(model, loader, device):
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for token_ids, lengths, labels in tqdm(loader, desc="  Evaluating", leave=False):
            token_ids = token_ids.to(device)
            lengths   = lengths.to(device)
            logits    = model(token_ids, lengths)
            probs     = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs.tolist())
            all_labels.extend(labels.numpy().tolist())
    return np.array(all_labels).astype(int), np.array(all_probs)


def main(epochs=10, sample_n=None, batch_size=64, seed=508):
    print("\n" + "="*65)
    print("  PHASE 3 — BiLSTM Model")
    print("="*65)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Load + clean ──────────────────────────────────────────────────────────
    df = load_isot(sample_n=sample_n, seed=seed)
    cleaner = TextCleaner()
    print("\n[Preprocessing] Cleaning text...")
    df["text_clean"] = cleaner.clean_batch(df["text"].tolist())

    # Drop rows whose cleaned text is empty — pack_padded_sequence requires len > 0
    before = len(df)
    df = df[df["text_clean"].str.strip().str.len() > 0].reset_index(drop=True)
    dropped = before - len(df)
    if dropped:
        print(f"[Preprocessing] Dropped {dropped} rows with empty cleaned text")

    # ── Split ─────────────────────────────────────────────────────────────────
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=seed, stratify=df["label"]
    )

    # ── Build vocabulary on TRAIN only (no data leakage) ─────────────────────
    print("\n[Vocabulary] Building from training data...")
    vocab = build_vocab(train_df["text_clean"].tolist())

    # ── Datasets + loaders ────────────────────────────────────────────────────
    train_ds = BiLSTMDataset(train_df["text_clean"].tolist(), train_df["label"].tolist(), vocab)
    test_ds  = BiLSTMDataset(test_df["text_clean"].tolist(),  test_df["label"].tolist(),  vocab)

    train_loader = DataLoader(train_ds, batch_size=batch_size,   shuffle=True,  num_workers=2)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size*2, shuffle=False, num_workers=2)

    print(f"Train: {len(train_ds)}  |  Test: {len(test_ds)}")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = BiLSTMClassifier(
        vocab_size=len(vocab),
        embed_dim=256,
        hidden_dim=512,
        num_layers=2,
        dropout=0.4,
    ).to(device)

    optimizer = Adam(model.parameters(), lr=1e-3)
    loss_fn   = nn.BCEWithLogitsLoss()
    scaler    = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    # ── Training loop ─────────────────────────────────────────────────────────
    train_losses = []
    for epoch in range(1, epochs + 1):
        print(f"\n── Epoch {epoch}/{epochs} ──────────────────────")
        loss = train_epoch(model, train_loader, optimizer, loss_fn, device, scaler)
        train_losses.append(loss)
        print(f"  Train Loss: {loss:.4f}")

    # ── Final evaluation ──────────────────────────────────────────────────────
    y_true, y_probs = get_predictions(model, test_loader, device)
    y_pred = (y_probs >= 0.5).astype(int)

    metrics = evaluate_model(
        model_name="BiLSTM",
        y_true=y_true,
        y_pred=y_pred,
        y_probs=y_probs,
        save_dir="results",
        dataset_name="ISOT",
    )
    append_to_results(metrics)

    plot_training_curve(train_losses, model_name="BiLSTM")

    # ── Save model ────────────────────────────────────────────────────────────
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/bilstm.pth")
    print("\nBiLSTM weights saved → models/bilstm.pth")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",  type=int, default=10)
    parser.add_argument("--sample",  type=int, default=None)
    parser.add_argument("--batch",   type=int, default=64)
    parser.add_argument("--seed",    type=int, default=508)
    args = parser.parse_args()
    main(epochs=args.epochs, sample_n=args.sample, batch_size=args.batch, seed=args.seed)
