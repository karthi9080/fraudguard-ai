"""Case memory (RAG vector store): turn a transaction's model features into a search vector.

vector = standardize( sign(x) * log1p(|x|) ) over the 21 model FEATURES (missing -> 0 after scaling)
  - log1p tames amounts/counts so $5,000 vs $50 does not swamp every other feature
  - standardizing (mean/std fitted by tools/build_case_memory.py) puts every feature on the same
    scale, so cosine similarity compares the PATTERN (night? burst? new merchant? far above normal?)

The scaler lives in models/artifacts/memory_scaler.json, next to the model it belongs to.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from common.model_features import FEATURES

ROOT = Path(__file__).resolve().parent.parent
SCALER_FILE = ROOT / "models" / "artifacts" / "memory_scaler.json"
DIM = len(FEATURES)


def transform(matrix: np.ndarray) -> np.ndarray:
    m = np.asarray(matrix, dtype=float)
    return np.sign(m) * np.log1p(np.abs(m))


def fit_scaler(matrix: np.ndarray) -> dict:
    t = transform(matrix)
    mean = np.nanmean(t, axis=0)
    std = np.nanstd(t, axis=0)
    std = np.where(std > 1e-6, std, 1.0)
    scaler = {"features": FEATURES, "mean": np.nan_to_num(mean).tolist(), "std": std.tolist()}
    SCALER_FILE.parent.mkdir(parents=True, exist_ok=True)
    SCALER_FILE.write_text(json.dumps(scaler, indent=1))
    return scaler


_cache: dict | None = None


def load_scaler() -> dict:
    global _cache
    if _cache is None:
        if not SCALER_FILE.exists():
            raise FileNotFoundError(f"{SCALER_FILE} missing: run python tools/build_case_memory.py first")
        _cache = json.loads(SCALER_FILE.read_text())
        if _cache["features"] != FEATURES:
            raise ValueError("memory_scaler.json was built for different features: rebuild the case memory")
    return _cache


def embed_matrix(matrix: np.ndarray, scaler: dict | None = None) -> np.ndarray:
    s = scaler or load_scaler()
    z = (transform(matrix) - np.array(s["mean"])) / np.array(s["std"])
    return np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)


def embed_features(features: dict) -> list[float]:
    """features: the scored_txn.features JSON (feature -> value or None)."""
    row = np.array([[np.nan if features.get(f) is None else float(features[f]) for f in FEATURES]])
    return embed_matrix(row)[0].tolist()


def to_pg(vec) -> str:
    """pgvector text literal: '[0.1,0.2,...]' (cast with ::vector in SQL)."""
    return "[" + ",".join(f"{float(v):.6f}" for v in vec) + "]"
