"""
Adaptive Persona System — FastAPI backend
==========================================
Endpoints
  POST /api/classify        — intent classifier
  POST /api/rag             — RAG conflict resolver
  GET  /api/timeline/stats  — aggregate persona stats
  GET  /api/timeline        — paginated timeline entries
  GET  /healthz             — health check
  GET  /                    — serves index.html
"""

import os, sys, json, pickle, warnings
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ── resolve sibling module paths ─────────────────────────────────────────────
ROOT = Path(__file__).parent.parent        # /home/claude
sys.path.insert(0, str(ROOT))

from intent_classifier      import predict, preprocess, augment_features
from rag_conflict_resolver  import resolve_conflict, build_mock_state_with_topic

# ── suppress sklearn version warning on load ─────────────────────────────────
warnings.filterwarnings("ignore", category=UserWarning)

# ── load assets once at startup ───────────────────────────────────────────────
MODEL_PATH    = ROOT / "intent_classifier.pkl"
TIMELINE_PATH = ROOT / "persona_timeline.json"

with open(MODEL_PATH, "rb") as f:
    _model = pickle.load(f)

with open(TIMELINE_PATH) as f:
    _timeline_data = json.load(f)

_rag_state = build_mock_state_with_topic()

# ── app ───────────────────────────────────────────────────────────────────────
app = FastAPI(title="Adaptive Persona System", version="1.0.0", docs_url="/docs")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── request/response models ───────────────────────────────────────────────────

class ClassifyRequest(BaseModel):
    text: str
    confidence_threshold: float = 0.35

class RAGRequest(BaseModel):
    query: str
    top_n: int = 5
    similarity_weight: float = 0.40
    recency_weight:    float = 0.35
    emotion_weight:    float = 0.25


# ── endpoints ─────────────────────────────────────────────────────────────────

@app.get("/healthz")
def health():
    return {"status": "ok", "model_loaded": _model is not None}


@app.post("/api/classify")
def classify(req: ClassifyRequest):
    if not req.text.strip():
        raise HTTPException(400, "text must not be empty")
    result = predict(_model, req.text, confidence_threshold=req.confidence_threshold)
    return result


@app.post("/api/rag")
def rag_query(req: RAGRequest):
    if not req.query.strip():
        raise HTTPException(400, "query must not be empty")
    answer, ranked_chunks, contradictions, metadata = resolve_conflict(
        req.query,
        _rag_state,
        top_n=req.top_n,
        recency_weight=req.recency_weight,
        similarity_weight=req.similarity_weight,
        emotion_weight=req.emotion_weight,
    )
    return {
        "answer": answer,
        "ranked_chunks": ranked_chunks,
        "contradictions": contradictions,
        "metadata": metadata,
    }


@app.get("/api/timeline/stats")
def timeline_stats():
    return _timeline_data["summary_stats"]


@app.get("/api/timeline")
def timeline(
    page:      int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200),
    drift_only: bool = Query(False),
    day_min:   Optional[int] = Query(None),
    day_max:   Optional[int] = Query(None),
):
    entries = _timeline_data["timeline"]
    if drift_only:
        entries = [e for e in entries if e["is_drift_point"]]
    if day_min is not None:
        entries = [e for e in entries if e["day"] >= day_min]
    if day_max is not None:
        entries = [e for e in entries if e["day"] <= day_max]

    total   = len(entries)
    start   = (page - 1) * page_size
    end     = start + page_size
    return {
        "total":     total,
        "page":      page,
        "page_size": page_size,
        "entries":   entries[start:end],
    }


# ── serve frontend ────────────────────────────────────────────────────────────

FRONTEND = Path(__file__).parent / "index.html"

@app.get("/", response_class=HTMLResponse)
def root():
    if not FRONTEND.exists():
        return HTMLResponse("<h1>Frontend not found. Place index.html in app/</h1>", 404)
    return FRONTEND.read_text(encoding="utf-8")
