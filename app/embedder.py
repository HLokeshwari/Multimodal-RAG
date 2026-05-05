import os
from functools import lru_cache
from typing import List

import numpy as np
from dotenv import load_dotenv

load_dotenv()

_EMBED_PROVIDER = os.getenv("EMBED_PROVIDER", "local").strip().lower()
MODEL_NAME = os.getenv("EMBED_MODEL", "jinaai/jina-embeddings-v3")
TARGET_DIM = int(os.getenv("EMBED_DIM", "1024"))
_AZURE_BATCH = max(1, int(os.getenv("AZURE_EMBEDDINGS_BATCH_SIZE", "64")))


def _l2_normalize_rows(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (vecs / norms).astype(np.float32)


# ── Azure OpenAI embeddings ──────────────────────────────────────────────────


@lru_cache(maxsize=1)
def _azure_embed_client():
    from openai import AzureOpenAI

    endpoint = (
        (os.getenv("AZURE_EMBEDDINGS_ENDPOINT") or os.getenv("AZURE_EMBEDDINGS_TARGET_URI"))
        or ""
    ).rstrip("/")
    key = (
        os.getenv("AZURE_EMBEDDINGS_API_KEY")
        or os.getenv("AZURE_EMBED_KEY")
        or os.getenv("AZURE_API_KEY")
    )
    version = os.getenv("AZURE_EMBEDDINGS_API_VERSION") or os.getenv("AZURE_API_VERSION")
    if not endpoint or not key:
        raise ValueError(
            "EMBED_PROVIDER=azure requires AZURE_EMBEDDINGS_ENDPOINT "
            "(or AZURE_EMBEDDINGS_TARGET_URI) and AZURE_EMBEDDINGS_API_KEY "
            "(or AZURE_EMBED_KEY or AZURE_API_KEY)."
        )
    if not version:
        raise ValueError(
            "EMBED_PROVIDER=azure requires AZURE_EMBEDDINGS_API_VERSION or AZURE_API_VERSION."
        )
    return AzureOpenAI(api_key=key, api_version=version, azure_endpoint=endpoint)


def _azure_deployment() -> str:
    d = os.getenv("AZURE_EMBEDDINGS_DEPLOYMENT")
    if not d:
        raise ValueError("EMBED_PROVIDER=azure requires AZURE_EMBEDDINGS_DEPLOYMENT.")
    return d


def _azure_embed_many(texts: List[str]) -> np.ndarray:
    """Single API call; input order preserved via response index."""
    client = _azure_embed_client()
    deployment = _azure_deployment()
    safe = [t if (t and t.strip()) else " " for t in texts]
    resp = client.embeddings.create(
        model=deployment,
        input=safe,
        dimensions=TARGET_DIM,
    )
    ordered = sorted(resp.data, key=lambda x: x.index)
    mat = np.array([item.embedding for item in ordered], dtype=np.float32)
    return _l2_normalize_rows(mat)


def _azure_embed_passages(texts: List[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, TARGET_DIM), dtype=np.float32)
    parts: List[np.ndarray] = []
    for i in range(0, len(texts), _AZURE_BATCH):
        parts.append(_azure_embed_many(texts[i : i + _AZURE_BATCH]))
    return np.vstack(parts)


def _azure_embed_query(text: str) -> np.ndarray:
    return _azure_embed_many([text])[0]


# ── Local SentenceTransformer ─────────────────────────────────────────────────


@lru_cache(maxsize=1)
def _local_model():
    from sentence_transformers import SentenceTransformer
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return SentenceTransformer(MODEL_NAME, device=device, trust_remote_code=True)


def _truncate_norm(vecs: np.ndarray) -> np.ndarray:
    """Matryoshka truncation: slice to TARGET_DIM and re-L2-normalize."""
    v = vecs[..., :TARGET_DIM].astype(np.float32)
    return _l2_normalize_rows(v)


def _local_embed_passages(texts: List[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, TARGET_DIM), dtype=np.float32)
    vecs = _local_model().encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        batch_size=16,
        show_progress_bar=True,
        task="retrieval.passage",
    )
    return _truncate_norm(vecs)


def _local_embed_query(text: str) -> np.ndarray:
    vec = _local_model().encode(
        [text],
        normalize_embeddings=True,
        convert_to_numpy=True,
        task="retrieval.query",
    )[0]
    return _truncate_norm(vec[None, :])[0]


# ── Public API ────────────────────────────────────────────────────────────────


def embed_passages(texts: List[str]) -> np.ndarray:
    if _EMBED_PROVIDER == "azure":
        return _azure_embed_passages(texts)
    return _local_embed_passages(texts)


def embed_query(text: str) -> np.ndarray:
    if _EMBED_PROVIDER == "azure":
        return _azure_embed_query(text)
    return _local_embed_query(text)
