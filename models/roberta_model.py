"""
models/roberta_model.py
Tier 3 — RoBERTa fine-tuning for fake news classification.
Refactored from main.py into a reusable class.
Core logic (AdamW, linear warmup, BCEWithLogitsLoss, AMP) is unchanged.
"""

import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from transformers import (
    RobertaTokenizer,
    RobertaForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# ── Config defaults ───────────────────────────────────────────────────────────
DEFAULT_CONFIG = {
    "model_name":   "roberta-base",
    "max_len":      256,
    "batch_size":   16,
    "epochs":       5,
    "lr":           2e-5,
    "warmup_ratio": 0.1,
    "seed":         508,
    "sample_n":     None,   # None = use full dataset
    "test_size":    0.2,
    "weights_path": "models/roberta_fake_news.pth",
}


def set_seed(seed: int = 508):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


# ── Dataset ───────────────────────────────────────────────────────────────────

class NewsDataset(Dataset):
    def __init__(self, texts: list, labels: list, tokenizer, max_len: int = 256):
        self.texts     = texts
        self.labels    = labels
        self.tokenizer = tokenizer
        self.max_len   = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            str(self.texts[idx]),
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels":         torch.tensor(self.labels[idx], dtype=torch.float),
        }


# ── Trainer ───────────────────────────────────────────────────────────────────

class RoBERTaTrainer:
    """
    End-to-end RoBERTa trainer/evaluator.

    Usage:
        trainer = RoBERTaTrainer(config={...})
        trainer.prepare_data(df)          # df must have 'text' and 'label' columns
        history = trainer.train()
        metrics = trainer.evaluate()      # returns dict for evaluate_model()
        trainer.save()
    """

    def __init__(self, config: dict = None):
        self.cfg = {**DEFAULT_CONFIG, **(config or {})}
        set_seed(self.cfg["seed"])

        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")
        self.scaler    = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())
        self.tokenizer = RobertaTokenizer.from_pretrained(self.cfg["model_name"])
        self.model     = None

        print(f"[RoBERTa] Device: {self.device}")

    # ── Data ──────────────────────────────────────────────────────────────────

    def prepare_data(self, df):
        """
        Split df into train/test loaders.
        df must have columns: 'text' (str) and 'label' (int 0/1).
        """
        if self.cfg["sample_n"]:
            df = df.sample(n=min(self.cfg["sample_n"], len(df)),
                           random_state=self.cfg["seed"])

        train_df, test_df = train_test_split(
            df,
            test_size=self.cfg["test_size"],
            random_state=self.cfg["seed"],
            stratify=df["label"],
        )

        train_ds = NewsDataset(
            train_df["text"].tolist(), train_df["label"].tolist(),
            self.tokenizer, self.cfg["max_len"]
        )
        test_ds = NewsDataset(
            test_df["text"].tolist(), test_df["label"].tolist(),
            self.tokenizer, self.cfg["max_len"]
        )

        self.train_loader = DataLoader(train_ds, batch_size=self.cfg["batch_size"], shuffle=True,  num_workers=2, pin_memory=True)
        self.test_loader  = DataLoader(test_ds,  batch_size=self.cfg["batch_size"]*2, shuffle=False, num_workers=2, pin_memory=True)

        # Store raw test data for external evaluate_model() call
        self.test_texts  = test_df["text"].tolist()
        self.test_labels = test_df["label"].tolist()

        print(f"[RoBERTa] Train: {len(train_ds)}  |  Test: {len(test_ds)}")

    # ── Training ──────────────────────────────────────────────────────────────

    def _build_model(self):
        self.model = RobertaForSequenceClassification.from_pretrained(
            self.cfg["model_name"], num_labels=1
        ).to(self.device)

        total_steps = len(self.train_loader) * self.cfg["epochs"]
        warmup_steps = int(self.cfg["warmup_ratio"] * total_steps)

        self.optimizer = AdamW(self.model.parameters(), lr=self.cfg["lr"], weight_decay=0.01)
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )
        self.loss_fn = nn.BCEWithLogitsLoss()

    def train(self) -> dict:
        """Full training loop. Returns history dict with losses per epoch."""
        self._build_model()
        history = {"train_loss": [], "val_acc": [], "val_f1": []}

        for epoch in range(1, self.cfg["epochs"] + 1):
            print(f"\n── Epoch {epoch}/{self.cfg['epochs']} ──────────────────────")
            train_loss = self._train_epoch()
            val_metrics = self._eval_epoch()

            history["train_loss"].append(train_loss)
            history["val_acc"].append(val_metrics["accuracy"])
            history["val_f1"].append(val_metrics["f1_macro"])

            print(f"  Loss:     {train_loss:.4f}")
            print(f"  Accuracy: {val_metrics['accuracy']:.4f}")
            print(f"  F1 Macro: {val_metrics['f1_macro']:.4f}")
            print(f"  AUC-ROC:  {val_metrics['auc_roc']:.4f}")

        return history

    def _train_epoch(self) -> float:
        self.model.train()
        losses = []

        for batch in tqdm(self.train_loader, desc="  Training", leave=False):
            self.optimizer.zero_grad()
            input_ids      = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels         = batch["labels"].to(self.device)

            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                logits = self.model(input_ids=input_ids,
                                    attention_mask=attention_mask).logits.squeeze()
                loss   = self.loss_fn(logits, labels)

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()
            losses.append(loss.item())

        return float(np.mean(losses))

    def _eval_epoch(self) -> dict:
        """Quick eval during training (no plots). Returns basic metrics."""
        from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

        self.model.eval()
        all_probs, all_labels = [], []

        with torch.no_grad():
            for batch in tqdm(self.test_loader, desc="  Evaluating", leave=False):
                input_ids      = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels         = batch["labels"].cpu().numpy()

                logits = self.model(input_ids=input_ids,
                                    attention_mask=attention_mask).logits.squeeze()
                probs  = torch.sigmoid(logits).cpu().numpy()

                all_probs.extend(probs.tolist() if probs.ndim > 0 else [probs.item()])
                all_labels.extend(labels.tolist())

        y_true  = np.array(all_labels).astype(int)
        y_probs = np.array(all_probs)
        y_pred  = (y_probs >= 0.5).astype(int)

        return {
            "accuracy": round(accuracy_score(y_true, y_pred), 4),
            "f1_macro": round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
            "auc_roc":  round(roc_auc_score(y_true, y_probs), 4),
        }

    # ── Inference ─────────────────────────────────────────────────────────────

    def get_predictions(self, texts: list = None) -> tuple:
        """
        Run inference on texts (defaults to test set).
        Returns (y_true, y_pred, y_probs) numpy arrays.
        """
        if texts is None:
            loader = self.test_loader
            y_true = np.array(self.test_labels).astype(int)
        else:
            ds     = NewsDataset(texts, [0]*len(texts), self.tokenizer, self.cfg["max_len"])
            loader = DataLoader(ds, batch_size=self.cfg["batch_size"]*2, shuffle=False)
            y_true = None

        self.model.eval()
        all_probs = []

        with torch.no_grad():
            for batch in tqdm(loader, desc="  Inference", leave=False):
                input_ids      = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                logits = self.model(input_ids=input_ids,
                                    attention_mask=attention_mask).logits.squeeze()
                probs  = torch.sigmoid(logits).cpu().numpy()
                all_probs.extend(probs.tolist() if probs.ndim > 0 else [probs.item()])

        y_probs = np.array(all_probs)
        y_pred  = (y_probs >= 0.5).astype(int)
        return y_true, y_pred, y_probs

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str = None):
        path = path or self.cfg["weights_path"]
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.model.state_dict(), path)
        print(f"[RoBERTa] Weights saved → {path}")

    def load(self, path: str = None):
        path = path or self.cfg["weights_path"]
        self.model = RobertaForSequenceClassification.from_pretrained(
            self.cfg["model_name"], num_labels=1
        ).to(self.device)
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        self.model.eval()
        print(f"[RoBERTa] Weights loaded ← {path}")
