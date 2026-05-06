"""
api/demo.py
FastAPI inference endpoint for the trained RoBERTa fake news detector.
Loads weights from models/roberta_fake_news.pth (or legacy roberta_fake_news.pth).

Run:
    uvicorn api.demo:app --reload
    # or from project root:
    python -m uvicorn api.demo:app --reload --port 8000

Endpoint:
    POST /predict
    Body: {"text": "your news article text here"}
    Returns: {"label": "real" | "fake", "confidence": 0.9234}
"""

import os
import traceback
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from transformers import RobertaTokenizer, RobertaForSequenceClassification

app = FastAPI(title="Fake News Detector API", version="2.1")

# Path to the bundled UI (lives next to this file)
_UI_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")

# Pick the best available device — CUDA on Linux/Windows GPUs, MPS on Apple Silicon, CPU fallback.
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

MAX_LEN = 256

# ── Load model at startup ─────────────────────────────────────────────────────
tokenizer = RobertaTokenizer.from_pretrained("roberta-base")
model     = RobertaForSequenceClassification.from_pretrained("roberta-base", num_labels=1)

# Check multiple possible weight locations
_weight_paths = [
    "models/roberta_fake_news.pth",
    "roberta_fake_news.pth",
]
_loaded = False
for _path in _weight_paths:
    if os.path.exists(_path):
        # IMPORTANT: load weights on CPU first, then move the model to the target device.
        # PyTorch + MPS has a known "Unaligned blit request" bug if you load directly to MPS.
        state = torch.load(_path, map_location="cpu")
        model.load_state_dict(state)
        print(f"[API] Loaded weights from: {_path}")
        _loaded = True
        break

if not _loaded:
    print("[API] WARNING: No weights file found. Model is using random weights.")
    print("[API] Run experiments/run_roberta.py to train and save weights.")

model.to(device)
model.eval()
print(f"[API] Model ready on device: {device}")


# ── Request schema ────────────────────────────────────────────────────────────

class NewsInput(BaseModel):
    text: str


# ── Inference function ────────────────────────────────────────────────────────

def predict(text: str) -> tuple[str, float]:
    # Modern tokenizer call (encode_plus is deprecated in transformers 5.x).
    inputs = tokenizer(
        text,
        max_length=MAX_LEN,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    input_ids      = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        # logits shape is (1, 1) for num_labels=1 — flatten to scalar
        prob   = torch.sigmoid(logits).flatten()[0].item()

    label = "real" if prob >= 0.5 else "fake"
    confidence = prob if label == "real" else 1 - prob
    return label, round(confidence, 4)


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    """Serve the demo UI when available; fall back to JSON metadata otherwise."""
    if os.path.exists(_UI_PATH):
        return FileResponse(_UI_PATH, media_type="text/html")
    return JSONResponse({
        "message": "Fake News Detection API",
        "usage": "POST /predict with JSON body: {'text': 'your article text'}",
        "docs": "/docs",
    })


@app.post("/predict")
def predict_endpoint(input: NewsInput):
    if not input.text.strip():
        raise HTTPException(status_code=400, detail="Empty text provided.")

    try:
        label, confidence = predict(input.text)
    except Exception as e:
        # Surface the real error in the JSON instead of returning an opaque 500.
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"Inference failed: {type(e).__name__}: {e}",
        )

    return {
        "label":      label,
        "confidence": confidence,
        "note":       f"Confidence = probability of being '{label}'",
    }


@app.get("/health")
def health():
    return {"status": "ok", "device": str(device)}
