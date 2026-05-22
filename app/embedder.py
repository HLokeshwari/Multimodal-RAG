import os
from functools import lru_cache
from typing import List

import numpy as np
from dotenv import load_dotenv

load_dotenv()

# Defaults (used when model is not explicitly specified)
_DEFAULT_PROVIDER = os.getenv("EMBED_PROVIDER", "azure").strip().lower()
_JINA_MODEL_NAME  = os.getenv("EMBED_MODEL", "jinaai/jina-embeddings-v3")
_AZURE_BATCH      = max(1, int(os.getenv("AZURE_EMBEDDINGS_BATCH_SIZE", "64")))

# Per-model dimensions
DIMS = {"azure": 3072, "jina": 1024, "clip": 512}


def _l2_normalize_rows(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (vecs / norms).astype(np.float32)


# ── Azure OpenAI embeddings ───────────────────────────────────────────────────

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
            "model=azure requires AZURE_EMBEDDINGS_ENDPOINT "
            "(or AZURE_EMBEDDINGS_TARGET_URI) and AZURE_EMBEDDINGS_API_KEY."
        )
    if not version:
        raise ValueError("model=azure requires AZURE_EMBEDDINGS_API_VERSION or AZURE_API_VERSION.")
    return AzureOpenAI(api_key=key, api_version=version, azure_endpoint=endpoint)


def _azure_deployment() -> str:
    d = os.getenv("AZURE_EMBEDDINGS_DEPLOYMENT")
    if not d:
        raise ValueError("model=azure requires AZURE_EMBEDDINGS_DEPLOYMENT env var.")
    return d


def _azure_embed_many(texts: List[str], target_dim: int) -> np.ndarray:
    """Single API call; input order preserved via response index."""
    client     = _azure_embed_client()
    deployment = _azure_deployment()
    safe       = [t if (t and t.strip()) else " " for t in texts]
    resp = client.embeddings.create(
        model=deployment,
        input=safe,
        dimensions=target_dim,
    )
    ordered = sorted(resp.data, key=lambda x: x.index)
    mat = np.array([item.embedding for item in ordered], dtype=np.float32)
    return _l2_normalize_rows(mat)


def _azure_embed_passages(texts: List[str]) -> np.ndarray:
    dim = DIMS["azure"]
    if not texts:
        return np.zeros((0, dim), dtype=np.float32)
    parts: List[np.ndarray] = []
    for i in range(0, len(texts), _AZURE_BATCH):
        parts.append(_azure_embed_many(texts[i : i + _AZURE_BATCH], dim))
    return np.vstack(parts)


def _azure_embed_query(text: str) -> np.ndarray:
    return _azure_embed_many([text], DIMS["azure"])[0]


# ── Local JinaAI SentenceTransformer ─────────────────────────────────────────

@lru_cache(maxsize=1)
def _jina_model():
    from sentence_transformers import SentenceTransformer
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return SentenceTransformer(_JINA_MODEL_NAME, device=device, trust_remote_code=True)


def _jina_truncate_norm(vecs: np.ndarray) -> np.ndarray:
    """Matryoshka truncation: slice to 1024 and re-L2-normalize."""
    target_dim = DIMS["jina"]
    v = vecs[..., :target_dim].astype(np.float32)
    return _l2_normalize_rows(v)


def _jina_embed_passages(texts: List[str]) -> np.ndarray:
    dim = DIMS["jina"]
    if not texts:
        return np.zeros((0, dim), dtype=np.float32)
    vecs = _jina_model().encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        batch_size=16,
        show_progress_bar=True,
        task="retrieval.passage",
    )
    return _jina_truncate_norm(vecs)


def _jina_embed_query(text: str) -> np.ndarray:
    vec = _jina_model().encode(
        [text],
        normalize_embeddings=True,
        convert_to_numpy=True,
        task="retrieval.query",
    )[0]
    return _jina_truncate_norm(vec[None, :])[0]


# ── Public API ────────────────────────────────────────────────────────────────

# ── CLIP (multimodal: unified text + image embedding, 512-dim) ───────────────

@lru_cache(maxsize=1)
def _clip_model_and_processor():
    from transformers import CLIPProcessor, CLIPModel
    import torch

    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model.eval()
    return model, processor


def _clip_embed_texts(texts: List[str]) -> np.ndarray:
    import torch

    model, processor = _clip_model_and_processor()
    results = []
    for text in texts:
        inputs = processor(
            text=text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        )
        with torch.no_grad():
            # Use text_model + text_projection directly to avoid transformers
            # version differences where get_text_features() returns a dataclass
            # (BaseModelOutputWithPooling) instead of a raw tensor.
            text_out = model.text_model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
            )
            features = model.text_projection(text_out.pooler_output)
            features = features / features.norm(dim=-1, keepdim=True)
            results.append(features.squeeze().numpy())
    return _l2_normalize_rows(np.array(results, dtype=np.float32))


def _clip_embed_images(images) -> np.ndarray:
    """images: list of PIL Image objects."""
    import torch

    model, processor = _clip_model_and_processor()
    results = []
    for image in images:
        inputs = processor(images=image, return_tensors="pt")
        with torch.no_grad():
            # Use vision_model + visual_projection directly — same reason as above.
            vision_out = model.vision_model(
                pixel_values=inputs["pixel_values"],
            )
            features = model.visual_projection(vision_out.pooler_output)
            features = features / features.norm(dim=-1, keepdim=True)
            results.append(features.squeeze().numpy())
    return _l2_normalize_rows(np.array(results, dtype=np.float32))


def clip_embed_texts(texts: List[str]) -> np.ndarray:
    """Embed texts using CLIP text encoder (512-dim unified space)."""
    if not texts:
        return np.zeros((0, DIMS["clip"]), dtype=np.float32)
    return _clip_embed_texts(texts)


def clip_embed_query(text: str) -> np.ndarray:
    """Embed a single query using CLIP text encoder (512-dim)."""
    return _clip_embed_texts([text])[0]


def clip_embed_images(images) -> np.ndarray:
    """Embed PIL images using CLIP image encoder (512-dim unified space)."""
    if not images:
        return np.zeros((0, DIMS["clip"]), dtype=np.float32)
    return _clip_embed_images(images)


# ── Public API ────────────────────────────────────────────────────────────────

def embed_passages(texts: List[str], model: str | None = None) -> np.ndarray:
    """Embed a list of passage texts.

    Args:
        texts: texts to embed.
        model: "azure", "jina", or "clip". Defaults to EMBED_PROVIDER env var.
    """
    m = (model or _DEFAULT_PROVIDER).lower()
    if m == "azure":
        return _azure_embed_passages(texts)
    if m == "jina":
        return _jina_embed_passages(texts)
    if m == "clip":
        return clip_embed_texts(texts)
    raise ValueError(f"Unknown embed model '{m}'. Use 'azure', 'jina', or 'clip'.")


def embed_query(text: str, model: str | None = None) -> np.ndarray:
    """Embed a single query string.

    Args:
        text: query to embed.
        model: "azure", "jina", or "clip". Defaults to EMBED_PROVIDER env var.
    """
    m = (model or _DEFAULT_PROVIDER).lower()
    if m == "azure":
        return _azure_embed_query(text)
    if m == "jina":
        return _jina_embed_query(text)
    if m == "clip":
        return clip_embed_query(text)
    raise ValueError(f"Unknown embed model '{m}'. Use 'azure', 'jina', or 'clip'.")
