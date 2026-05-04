import os
from functools import lru_cache
from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer

# EMBED_MODEL=Qwen/Qwen3-Embedding-8B   # commented out — too large
# EMBED_MODEL=BAAI/bge-m3                # commented out — using jina instead
MODEL_NAME = os.getenv("EMBED_MODEL", "jinaai/jina-embeddings-v3")
TARGET_DIM = int(os.getenv("EMBED_DIM", "1024"))


@lru_cache(maxsize=1)
def _model() -> SentenceTransformer:
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return SentenceTransformer(MODEL_NAME, device=device, trust_remote_code=True)


def _truncate_norm(vecs: np.ndarray) -> np.ndarray:
    """Matryoshka truncation: slice to TARGET_DIM and re-L2-normalize."""
    v = vecs[..., :TARGET_DIM].astype(np.float32)
    norms = np.linalg.norm(v, axis=-1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return v / norms


def embed_passages(texts: List[str]) -> np.ndarray:
    vecs = _model().encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        batch_size=16,
        show_progress_bar=True,
        task="retrieval.passage",
    )
    return _truncate_norm(vecs)


def embed_query(text: str) -> np.ndarray:
    vec = _model().encode(
        [text],
        normalize_embeddings=True,
        convert_to_numpy=True,
        task="retrieval.query",
    )[0]
    return _truncate_norm(vec[None, :])[0]
