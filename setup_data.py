"""
setup_data.py
Phase 2 — Download LIAR and GossipCop datasets.
Run this ONCE before running any experiments.

Usage:
    python setup_data.py              # download everything
    python setup_data.py --liar-only
    python setup_data.py --gcop-only
"""

import argparse
import os
import sys


def download_liar():
    """
    Download LIAR-style dataset from HuggingFace.
    Uses chengxuphd/liar2 — modern parquet mirror with the same 6 truth labels
    as the original LIAR (the original 'liar' dataset uses a script-based loader
    that's no longer supported in datasets >= 3.0).
    Integer labels are mapped back to original string labels so the existing
    loader.py works unchanged.
    """
    print("\n── Downloading LIAR Dataset ─────────────────────────────────────")
    from datasets import load_dataset

    os.makedirs("data/liar", exist_ok=True)
    print("Loading from HuggingFace hub (chengxuphd/liar2)...")
    ds = load_dataset("chengxuphd/liar2")

    INT_TO_STR = {
        0: "pants-fire",
        1: "false",
        2: "barely-true",
        3: "half-true",
        4: "mostly-true",
        5: "true",
    }

    split_map = {"train": "train", "validation": "valid", "test": "test"}
    for hf_split, fname in split_map.items():
        if hf_split in ds:
            df = ds[hf_split].to_pandas()
            df["label"] = df["label"].map(INT_TO_STR)
            out_path = f"data/liar/{fname}.tsv"
            df.to_csv(out_path, sep="\t", index=False)
            print(f"  Saved: {out_path}  ({len(df)} rows)")

    print("[LIAR] Download complete.")


def download_gossipcop():
    """
    Download GossipCop via HuggingFace datasets.
    Falls back to instructions if not available.
    """
    print("\n── Downloading GossipCop Dataset ────────────────────────────────")
    os.makedirs("data/gossipcop", exist_ok=True)

    # Try HuggingFace first (several mirrors exist)
    hf_options = [
        ("GonzaloA/fake_news", None),      # has 'text' + 'label' columns
        ("fhamborg/news_clippings", None),  # alternative
    ]

    from datasets import load_dataset

    for dataset_id, config in hf_options:
        try:
            print(f"  Trying: {dataset_id} ...")
            ds = load_dataset(dataset_id, config) if config else load_dataset(dataset_id)
            # Combine all splits into one file
            import pandas as pd
            dfs = []
            for split in ds.keys():
                dfs.append(ds[split].to_pandas())
            combined = pd.concat(dfs, ignore_index=True)
            out_path = "data/gossipcop/gossipcop.csv"
            combined.to_csv(out_path, index=False)
            print(f"  Saved: {out_path}  ({len(combined)} rows)")
            print(f"  Columns: {combined.columns.tolist()}")
            print("[GossipCop] Download complete.")
            return
        except Exception as e:
            print(f"  Failed ({dataset_id}): {e}")

    # Fallback — try fakenewsnet package
    print("\n  Trying fakenewsnet package...")
    try:
        os.system(f"{sys.executable} -m pip install fakenewsnet --quiet")
        print("  NOTE: fakenewsnet requires a News API key and downloads via scraping.")
        print("  For quick setup, manually download from:")
        print("  https://github.com/KaiDMML/FakeNewsNet/tree/master/dataset")
        print("  Place gossipcop_fake.csv and gossipcop_real.csv in data/gossipcop/")
    except Exception as e:
        print(f"  fakenewsnet failed: {e}")

    print("\n[GossipCop] Manual download required if automated download failed.")
    print("  Alternative: the project will still run with ISOT + LIAR (2 platforms).")


def verify_isot():
    """Check ISOT files exist in correct location."""
    print("\n── Verifying ISOT Dataset ───────────────────────────────────────")
    paths = ["data/isot/Fake.csv", "data/Fake.csv", "data/isot/True.csv", "data/True.csv"]
    found_fake = any(os.path.exists(p) for p in paths[:2])
    found_true = any(os.path.exists(p) for p in paths[2:])

    if found_fake and found_true:
        # Ensure copies exist in data/isot/
        import shutil
        os.makedirs("data/isot", exist_ok=True)
        for src, dst in [("data/Fake.csv", "data/isot/Fake.csv"),
                          ("data/True.csv", "data/isot/True.csv")]:
            if os.path.exists(src) and not os.path.exists(dst):
                shutil.copy(src, dst)
                print(f"  Copied {src} → {dst}")
        print("[ISOT] OK — Fake.csv and True.csv found.")
    else:
        missing = []
        if not found_fake: missing.append("Fake.csv")
        if not found_true: missing.append("True.csv")
        print(f"[ISOT] WARNING: Missing: {missing}")
        print("  Place Fake.csv and True.csv in data/isot/")


def install_dependencies():
    """Install any missing Python dependencies."""
    print("\n── Installing Dependencies ───────────────────────────────────────")
    pkgs = [
        "nltk",
        "scikit-learn",
        "seaborn",
        "tqdm",
        "datasets",
        "torch",
        "transformers",
        "fastapi",
        "uvicorn",
        "pandas",
        "matplotlib",
    ]
    for pkg in pkgs:
        try:
            __import__(pkg.replace("-", "_"))
        except ImportError:
            print(f"  Installing {pkg}...")
            os.system(f"{sys.executable} -m pip install {pkg} --quiet")
    print("Dependencies OK.")


def main(liar_only=False, gcop_only=False):
    print("="*65)
    print("  setup_data.py — Dataset Download & Verification")
    print("="*65)

    install_dependencies()
    verify_isot()

    if not gcop_only:
        download_liar()

    if not liar_only:
        download_gossipcop()

    print("\n" + "="*65)
    print("  Setup complete. You can now run:")
    print("    python experiments/run_baselines.py")
    print("    python experiments/run_bilstm.py")
    print("    python experiments/run_roberta.py")
    print("    python evaluation/cross_domain.py")
    print("="*65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--liar-only", action="store_true")
    parser.add_argument("--gcop-only", action="store_true")
    args = parser.parse_args()
    main(liar_only=args.liar_only, gcop_only=args.gcop_only)
