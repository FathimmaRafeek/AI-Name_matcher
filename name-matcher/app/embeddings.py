"""Optional semantic embeddings (sentence-transformers).

Enabled with ENABLE_EMBEDDINGS=1. Helps with cross-script and transliterated
names (e.g. "دونالد ترامب" vs "Donald Trump") that pure string metrics miss.
If the package is not installed the matcher silently runs without it.
"""
from __future__ import annotations

import logging
import os

import numpy as np

log = logging.getLogger(__name__)

MODEL_NAME = os.getenv("EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")


class Embedder:
    def __init__(self) -> None:
        self.model = None
        if os.getenv("ENABLE_EMBEDDINGS", "0") != "1":
            return
        try:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(MODEL_NAME)
            log.info("Embeddings enabled: %s", MODEL_NAME)
        except Exception as exc:  # pragma: no cover - optional dependency
            log.warning("Embeddings disabled (%s)", exc)

    @property
    def enabled(self) -> bool:
        return self.model is not None

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)
