"""
preprocessing/loader.py
Unified dataset loader for ISOT, LIAR, and GossipCop.
All loaders return a DataFrame with columns: ['text', 'label', 'source']
  label: 0 = fake, 1 = real
  source: dataset name string
"""

import os
import pandas as pd
from sklearn.utils import shuffle

# ── LIAR label binarisation ───────────────────────────────────────────────────
# Original LIAR has 6 classes. We map to binary: credible=1, not credible=0.
# "half-true" is dropped (ambiguous) for cleaner signal.
LIAR_LABEL_MAP = {
    "true":        1,
    "mostly-true": 1,
    "barely-true": 0,
    "false":       0,
    "pants-fire":  0,
    # "half-true" intentionally excluded — ambiguous
}


def load_isot(data_dir: str = "data/isot",
              sample_n: int = None,
              seed: int = 508) -> pd.DataFrame:
    """
    Load the ISOT Fake News Dataset.
    Fake.csv → label 0, True.csv → label 1.
    """
    fake_path = os.path.join(data_dir, "Fake.csv")
    true_path = os.path.join(data_dir, "True.csv")

    if not os.path.exists(fake_path) or not os.path.exists(true_path):
        raise FileNotFoundError(
            f"ISOT data not found at {data_dir}. "
            "Make sure Fake.csv and True.csv are inside data/isot/"
        )

    fake = pd.read_csv(fake_path, on_bad_lines="skip")
    true = pd.read_csv(true_path, on_bad_lines="skip")

    fake["label"] = 0
    true["label"] = 1

    # Combine title + text for richer features
    for df in [fake, true]:
        df["text"] = (
            df.get("title", pd.Series([""] * len(df))).fillna("").astype(str)
            + " "
            + df.get("text", pd.Series([""] * len(df))).fillna("").astype(str)
        ).str.strip()

    df = pd.concat([fake[["text", "label"]], true[["text", "label"]]], ignore_index=True)
    df = shuffle(df, random_state=seed).reset_index(drop=True)
    df["source"] = "isot"

    if sample_n:
        df = df.sample(n=min(sample_n, len(df)), random_state=seed).reset_index(drop=True)

    print(f"[ISOT] Loaded {len(df)} articles  | fake={int((df.label==0).sum())}  real={int((df.label==1).sum())}")
    return df[["text", "label", "source"]]


def load_liar(data_dir: str = "data/liar",
              splits: list = ("train", "valid", "test"),
              seed: int = 508) -> pd.DataFrame:
    """
    Load the LIAR dataset (political claims from PolitiFact).
    Expected files: train.tsv / valid.tsv / test.tsv
    Download:
        from datasets import load_dataset
        ds = load_dataset('liar')
        for split in ['train','validation','test']:
            ds[split].to_csv(f'data/liar/{split.replace("validation","valid")}.tsv', sep='\\t', index=False)
    """
    dfs = []
    split_map = {"train": "train", "valid": "valid", "validation": "valid", "test": "test"}

    for split in splits:
        fname = split_map.get(split, split)
        for ext in [".tsv", ".csv"]:
            fpath = os.path.join(data_dir, fname + ext)
            if os.path.exists(fpath):
                sep = "\t" if ext == ".tsv" else ","
                try:
                    df = pd.read_csv(fpath, sep=sep, on_bad_lines="skip")
                except Exception as e:
                    print(f"[LIAR] Warning reading {fpath}: {e}")
                    continue
                dfs.append(df)
                break

    if not dfs:
        raise FileNotFoundError(
            f"LIAR data not found at {data_dir}. Run setup_data.py to download."
        )

    df = pd.concat(dfs, ignore_index=True)

    # Detect label and text columns (HuggingFace export has specific names)
    label_col = next((c for c in df.columns if "label" in c.lower()), None)
    text_col  = next((c for c in ["statement", "text", "claim"] if c in df.columns), None)

    if label_col is None or text_col is None:
        raise ValueError(f"[LIAR] Cannot find label/text columns. Columns: {df.columns.tolist()}")

    df = df.rename(columns={text_col: "text", label_col: "label_raw"})
    df["label"] = df["label_raw"].astype(str).str.strip().str.lower().map(LIAR_LABEL_MAP)
    df = df.dropna(subset=["label", "text"])
    df["label"] = df["label"].astype(int)
    df["source"] = "liar"
    df = shuffle(df, random_state=seed).reset_index(drop=True)

    print(f"[LIAR] Loaded {len(df)} claims  | fake={int((df.label==0).sum())}  real={int((df.label==1).sum())}")
    return df[["text", "label", "source"]]


def load_gossipcop(data_dir: str = "data/gossipcop",
                   seed: int = 508) -> pd.DataFrame:
    """
    Load the GossipCop subset of FakeNewsNet (entertainment news).
    Expected files: gossipcop_fake.csv / gossipcop_real.csv
    OR a single combined file: gossipcop.csv with a 'label' column (0/1 or 'fake'/'real').
    Download:
        pip install fakenewsnet
        OR manually from https://github.com/KaiDMML/FakeNewsNet
    """
    combined = os.path.join(data_dir, "gossipcop.csv")
    fake_path = os.path.join(data_dir, "gossipcop_fake.csv")
    real_path = os.path.join(data_dir, "gossipcop_real.csv")

    if os.path.exists(combined):
        df = pd.read_csv(combined, on_bad_lines="skip")
        text_col = next((c for c in ["text", "title", "content", "news_url"] if c in df.columns), None)
        if text_col is None:
            raise ValueError(f"[GossipCop] Cannot find text column. Columns: {df.columns.tolist()}")
        df = df.rename(columns={text_col: "text"})
        # Normalise label
        if df["label"].dtype == object:
            df["label"] = df["label"].str.strip().str.lower().map({"fake": 0, "real": 1, "0": 0, "1": 1})
        df = df.dropna(subset=["label", "text"])
        df["label"] = df["label"].astype(int)

    elif os.path.exists(fake_path) and os.path.exists(real_path):
        fake = pd.read_csv(fake_path, on_bad_lines="skip")
        real = pd.read_csv(real_path, on_bad_lines="skip")
        # Use title as text if no 'text' column
        for d in [fake, real]:
            if "text" not in d.columns:
                d["text"] = d.get("title", pd.Series([""] * len(d))).fillna("").astype(str)
        fake["label"] = 0
        real["label"] = 1
        df = pd.concat([fake[["text", "label"]], real[["text", "label"]]], ignore_index=True)
    else:
        raise FileNotFoundError(
            f"GossipCop data not found at {data_dir}. Run setup_data.py to download."
        )

    df["source"] = "gossipcop"
    df = shuffle(df, random_state=seed).reset_index(drop=True)

    print(f"[GossipCop] Loaded {len(df)} articles  | fake={int((df.label==0).sum())}  real={int((df.label==1).sum())}")
    return df[["text", "label", "source"]]


def load_combined(sources: tuple = ("isot", "liar", "gossipcop"),
                  seed: int = 508) -> pd.DataFrame:
    """Load and concatenate all available datasets."""
    loaders = {
        "isot":      load_isot,
        "liar":      load_liar,
        "gossipcop": load_gossipcop,
    }
    dfs = []
    for src in sources:
        try:
            dfs.append(loaders[src]())
        except FileNotFoundError as e:
            print(f"[loader] Skipping {src}: {e}")

    if not dfs:
        raise RuntimeError("No datasets could be loaded. Run setup_data.py first.")

    combined = shuffle(pd.concat(dfs, ignore_index=True), random_state=seed).reset_index(drop=True)
    print(f"\n[Combined] Total: {len(combined)} samples  | "
          f"fake={int((combined.label==0).sum())}  real={int((combined.label==1).sum())}")
    return combined
