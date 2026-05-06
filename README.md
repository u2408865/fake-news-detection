# Fake News Detection — CN6000 Dissertation Project

Multi-model fake news detection benchmarked across three datasets (ISOT, LIAR, GossipCop-style) for the CN6000 BSc (Hons) Computer Science dissertation. Implements and compares Naive Bayes, Logistic Regression, SVM, BiLSTM, and a fine-tuned RoBERTa transformer, with cross-domain evaluation that exposes the gap between in-domain benchmark accuracy and real-world generalisation.

---

## Setup

### 1. Install Git LFS (one-time, per machine)

The trained model weights (`roberta_fake_news.pth`, `models/bilstm.pth`) are stored using [Git Large File Storage](https://git-lfs.com/). Install it once before cloning so the weights come down automatically:

**macOS:**
```bash
brew install git-lfs
git lfs install
```

**Windows:** download and run the installer from <https://git-lfs.com/>, then in PowerShell:
```powershell
git lfs install
```

**Linux (Ubuntu/Debian):**
```bash
sudo apt install git-lfs
git lfs install
```

### 2. Clone the repository

```bash
git clone https://github.com/u2408865/fake-news-detection.git
cd fake-news-detection
```

The `.pth` weight files are pulled automatically as part of the clone, as long as Git LFS was installed in step 1.

If you cloned the repo *before* installing LFS and ended up with tiny placeholder files, run this inside the repo to fix it:
```bash
git lfs pull
```

### 3. Create a virtual environment

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks the activation script, run this once:
```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

### 4. Install dependencies

```bash
pip install --upgrade pip
pip install torch transformers scikit-learn pandas matplotlib seaborn nltk datasets tqdm fastapi uvicorn jupyter notebook chardet hf_xet
```

Then download the NLTK corpora used by the preprocessing pipeline:
```bash
python -c "import nltk; nltk.download(['stopwords','wordnet','punkt','punkt_tab','omw-1.4'])"
```

### 5. Download the LIAR + GossipCop datasets

The ISOT dataset (`data/isot/Fake.csv` and `data/isot/True.csv`) is included in the repository. The LIAR and GossipCop datasets are pulled from HuggingFace by `setup_data.py`:

```bash
python setup_data.py
```

---

## Run the experiments

```bash
python experiments/run_roberta.py --eval-only --weights roberta_fake_news.pth
python experiments/run_baselines.py --sample 20000
python experiments/run_bilstm.py --epochs 3 --sample 10000 --batch 64
python evaluation/cross_domain.py --weights roberta_fake_news.pth --sample 2000
python experiments/compare_all.py
```

All generated CSVs and figures land in `results/`.

---

## Run the API + demo UI

```bash
python -m uvicorn api.demo:app --reload
```

Then open `http://127.0.0.1:8000/` in any browser for the interactive UI, or `http://127.0.0.1:8000/docs` for the Swagger docs. The `POST /predict` endpoint accepts:

```json
{ "text": "your news article text here" }
```

and returns:

```json
{ "label": "real" | "fake", "confidence": 0.9234 }
```

---

## Project layout

- `preprocessing/` — NLTK cleaner + unified dataset loader (ISOT / LIAR / GossipCop)
- `models/` — Naive Bayes, Logistic Regression, SVM, BiLSTM, RoBERTa
- `evaluation/` — universal metrics + cross-domain evaluator
- `experiments/` — runnable scripts for each model + master comparison
- `api/` — FastAPI inference endpoint and demo UI
- `results/` — generated charts, confusion matrices, ROC curves, comparison CSVs
- `viva_demo.ipynb` — live-demo notebook for the project walkthrough

---

## Headline result

| Model | F1 on ISOT (in-domain) | F1 on LIAR (cross-domain) |
|---|---|---|
| Naive Bayes | 0.9632 | — |
| Logistic Regression | 0.9872 | — |
| SVM | 0.9922 | — |
| BiLSTM | 0.9995 | — |
| **RoBERTa** | **1.0000** | **0.4074** |

A state-of-the-art transformer can achieve perfect accuracy on the dataset it was trained on, yet collapse to near-random performance when tested on a different *type* of fake news (short political claims vs. full news articles). This is the central empirical finding of the dissertation and is documented in detail in `dissertation_reference.md`.
