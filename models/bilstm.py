"""
models/bilstm.py
Tier 2 — Bidirectional LSTM deep learning baseline.
Sits between traditional ML (Tier 1) and RoBERTa (Tier 3) in the comparison.
Uses a learned word embedding layer + BiLSTM encoder + linear classification head.
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset
from collections import Counter
import numpy as np


# ── Vocabulary builder ────────────────────────────────────────────────────────

class Vocabulary:
    """Simple word-level vocabulary with UNK and PAD tokens."""

    PAD_TOKEN = "<pad>"
    UNK_TOKEN = "<unk>"

    def __init__(self, max_vocab: int = 50_000, min_freq: int = 2):
        self.max_vocab = max_vocab
        self.min_freq  = min_freq
        self.word2idx  = {}
        self.idx2word  = {}

    def build(self, texts: list):
        """Build vocab from a list of cleaned text strings."""
        counter = Counter()
        for text in texts:
            counter.update(text.split())

        # Special tokens first
        vocab = [self.PAD_TOKEN, self.UNK_TOKEN]
        vocab += [w for w, c in counter.most_common(self.max_vocab - 2)
                  if c >= self.min_freq]

        self.word2idx = {w: i for i, w in enumerate(vocab)}
        self.idx2word = {i: w for w, i in self.word2idx.items()}
        print(f"[BiLSTM Vocab] Size: {len(self.word2idx)}")
        return self

    def encode(self, text: str, max_len: int = 256) -> list:
        """Convert text → padded/truncated integer list."""
        unk_idx = self.word2idx[self.UNK_TOKEN]
        pad_idx = self.word2idx[self.PAD_TOKEN]
        ids = [self.word2idx.get(w, unk_idx) for w in text.split()[:max_len]]
        ids += [pad_idx] * (max_len - len(ids))
        return ids

    def __len__(self):
        return len(self.word2idx)


def build_vocab(texts: list, max_vocab: int = 50_000, min_freq: int = 2) -> Vocabulary:
    """Convenience wrapper: build and return a Vocabulary."""
    return Vocabulary(max_vocab=max_vocab, min_freq=min_freq).build(texts)


# ── PyTorch Dataset ───────────────────────────────────────────────────────────

class BiLSTMDataset(Dataset):
    """
    Dataset for BiLSTM. Returns (token_ids, length, label).
    Length is needed for pack_padded_sequence.
    """

    def __init__(self, texts: list, labels: list, vocab: Vocabulary, max_len: int = 256):
        self.encodings = [vocab.encode(t, max_len) for t in texts]
        self.labels    = labels
        self.lengths   = [min(len(t.split()), max_len) for t in texts]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.encodings[idx], dtype=torch.long),
            torch.tensor(self.lengths[idx],   dtype=torch.long),
            torch.tensor(self.labels[idx],    dtype=torch.float),
        )


# ── Model architecture ────────────────────────────────────────────────────────

class BiLSTMClassifier(nn.Module):
    """
    Bidirectional LSTM for binary fake news classification.

    Architecture:
        Embedding (vocab_size × embed_dim)
        → Dropout
        → BiLSTM (hidden_dim × 2 outputs due to bidirectionality)
        → Dropout
        → Linear(hidden_dim*2 → 1)   [binary logit]

    Use sigmoid(output) ≥ 0.5 for prediction.
    Use BCEWithLogitsLoss for training.
    """

    def __init__(
        self,
        vocab_size:  int,
        embed_dim:   int = 256,
        hidden_dim:  int = 512,
        num_layers:  int = 2,
        dropout:     float = 0.4,
        pad_idx:     int = 0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(hidden_dim * 2, 1)  # *2 = bidirectional concat

    def forward(self, token_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """
        Args:
            token_ids : (batch, seq_len)  integer token ids
            lengths   : (batch,)          actual sequence lengths (pre-padding)
        Returns:
            logits    : (batch,)          raw scores (apply sigmoid for probability)
        """
        embedded = self.dropout(self.embedding(token_ids))   # (B, L, E)

        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (hidden, _) = self.lstm(packed)
        # hidden: (num_layers * 2, B, hidden_dim)
        # Take last forward + last backward hidden state
        forward_h  = hidden[-2]   # (B, hidden_dim)
        backward_h = hidden[-1]   # (B, hidden_dim)
        combined   = torch.cat([forward_h, backward_h], dim=1)  # (B, hidden_dim*2)

        return self.fc(self.dropout(combined)).squeeze(1)   # (B,)
