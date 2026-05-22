"""
Multimodal ingest: extracts text chunks AND images from PDFs,
embeds both with CLIP (unified 512-dim space), and stores them
in the `pacca_doc_store_clip` pgvector table.

Metadata always includes `type: "text"` or `type: "image"` so
callers can distinguish retrieved chunks.
"""

import base64
import io
import json
import logging
import os
import time
from typing import Any, Dict, List, Optional

import fitz  # PyMuPDF
from PIL import Image

from db import get_conn, get_table, init_schema, release_conn
from chunker import paragraph_chunks_with_meta
from embedder import clip_embed_texts, clip_embed_images
from llm import caption_image

logger = logging.getLogger("uvicorn.error")

_CLIP_MODEL = "clip"


# ── PDF image detection ───────────────────────────────────────────────────────

def pdf_has_images(pdf_path: str) -> bool:
    """Return True if the PDF contains at least one embedded image.

    Used by the API's /api/detect endpoint so the UI can suggest the CLIP
    multimodal model before the user starts ingestion.
    """
    doc = fitz.open(pdf_path)
    try:
        for page in doc:
            if page.get_images(full=True):
                return True
    finally:
        doc.close()
    return False


# ── PDF image extraction ───────────────────────────────────────────────────────

def _extract_pdf_images(pdf_path: str, progress_cb=None) -> List[Dict[str, Any]]:
    """
    Extract all embedded images from a PDF and generate a GPT-4V text caption
    for each one.

    Returns a list of dicts:
        {
            "image_id":     str,   # "page_<i>_img_<j>"
            "page":         int,
            "pil_image":    PIL.Image,
            "image_base64": str,   # PNG encoded as base64
            "caption":      str,   # GPT-4V description (searchable text)
        }
    """
    doc = fitz.open(pdf_path)
    images: List[Dict[str, Any]] = []

    for page_idx, page in enumerate(doc):
        for img_idx, img in enumerate(page.get_images(full=True)):
            try:
                xref = img[0]
                base_image = doc.extract_image(xref)
                image_bytes = base_image["image"]

                pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

                buffered = io.BytesIO()
                pil_image.save(buffered, format="PNG")
                img_base64 = base64.b64encode(buffered.getvalue()).decode()

                image_id = f"page_{page_idx}_img_{img_idx}"
                images.append({
                    "image_id":     image_id,
                    "page":         page_idx,
                    "pil_image":    pil_image,
                    "image_base64": img_base64,
                    "caption":      "",  # filled in after all images extracted
                    "pdf_path":     pdf_path,  # kept for page-text fallback
                })
            except Exception as exc:
                logger.warning(
                    "multimodal_ingest: skipping image %d on page %d — %s",
                    img_idx, page_idx, exc,
                )

    doc.close()

    # ── Caption each image with GPT-4V ────────────────────────────────
    for idx, img_info in enumerate(images):
        if progress_cb:
            progress_cb("captioning_image", image=img_info["image_id"], index=idx + 1, total=len(images))
        caption = caption_image(img_info["image_base64"])

        if not caption:
            # GPT-4V refused or failed — fall back to PyMuPDF page text.
            # Many healthcare PDF pages are full-page images of scanned forms;
            # PyMuPDF can still read text embedded at the page level.
            try:
                fallback_doc = fitz.open(img_info["pdf_path"])
                page_text = fallback_doc[img_info["page"]].get_text("text").strip()
                fallback_doc.close()
                if page_text:
                    caption = f"[Page text fallback] {page_text}"
                    logger.info(
                        "multimodal_ingest: page-text fallback for %s — %d chars",
                        img_info["image_id"], len(caption),
                    )
            except Exception as fb_exc:
                logger.warning(
                    "multimodal_ingest: page-text fallback also failed for %s — %s",
                    img_info["image_id"], fb_exc,
                )

        img_info["caption"] = caption or ""
        if not img_info["caption"]:
            logger.warning(
                "multimodal_ingest: all caption fallbacks failed for %s — image will be skipped",
                img_info["image_id"],
            )
        else:
            logger.info(
                "multimodal_ingest: captioned %s — %d chars",
                img_info["image_id"], len(img_info["caption"]),
            )

    # Filter out images with no usable caption — embedding a placeholder like
    # "[Image: page_0_img_0]" produces a junk vector that pollutes search results.
    images = [img for img in images if img["caption"]]
    return images


# ── Deduplication helper ──────────────────────────────────────────────────────

def _check_hash(conn, table: str, file_hash: str, doc_name: str, namespace: str) -> Optional[str]:
    """
    Returns:
      "same_name"     → same filename + same content → skip
      "renamed:<old>" → different filename, same content → warn
      None            → new or modified → proceed
    """
    with conn.cursor() as cur:
        cur.execute(
            f"SELECT doc_name FROM {table} "
            f"WHERE metadata->>'file_hash' = %s AND namespace = %s LIMIT 1;",
            (file_hash, namespace),
        )
        row = cur.fetchone()
    if not row:
        return None
    existing = row[0]
    return "same_name" if existing == doc_name else f"renamed:{existing}"


# ── Main ingest entry point ───────────────────────────────────────────────────

def multimodal_ingest_file(
    file_path: str,
    doc_name: str,
    namespace: str = "default",
    extra_meta: Optional[Dict[str, Any]] = None,
    progress_cb=None,
) -> Dict[str, Any] | str:
    """
    Ingest a document (PDF preferred for images) into the CLIP pgvector table.

    * Text chunks → CLIP text encoder → stored with ``metadata.type = "text"``
    * PDF images  → CLIP image encoder → stored with ``metadata.type = "image"``

    Returns:
        dict  {"text_chunks": N, "images": M}  on success
        str   "skipped"                          on exact duplicate
        str   "duplicate:<original_doc_name>"    on content match under different name
    """
    started = time.perf_counter()
    table   = get_table(_CLIP_MODEL)

    def _progress(stage: str, **data):
        if progress_cb:
            progress_cb(stage, **data)

    # ── Schema ────────────────────────────────────────────────────────────────
    _progress("schema_init")
    init_schema(_CLIP_MODEL)

    # ── Text extraction ───────────────────────────────────────────────────────
    # CLIP's text encoder truncates at 77 tokens (~300 chars).  Use smaller
    # chunks so the full text of each chunk is actually embedded, not silently
    # cut off.  This prevents the second half of large chunks from being
    # invisible to vector search.
    _progress("chunking")
    text_chunks, text_meta_list = paragraph_chunks_with_meta(
        file_path, chunk_size=300, chunk_overlap=50,
    )
    _progress("chunking_done", chunks=len(text_chunks))

    # ── Image extraction (PDF only) ───────────────────────────────────────────
    ext = file_path.lower().rsplit(".", 1)[-1]
    image_data: List[Dict[str, Any]] = []
    if ext == "pdf":
        _progress("image_extraction")
        image_data = _extract_pdf_images(file_path, progress_cb=progress_cb)
        _progress("image_extraction_done", images=len(image_data))

    if not text_chunks and not image_data:
        logger.info("multimodal_ingest doc=%s stage=done chunks=0 images=0", doc_name)
        return {"text_chunks": 0, "images": 0}

    # ── Deduplication ─────────────────────────────────────────────────────────
    if text_meta_list:
        file_hash = text_meta_list[0]["file_hash"]
        conn = get_conn()
        try:
            status = _check_hash(conn, table, file_hash, doc_name, namespace)
        finally:
            release_conn(conn)
        if status == "same_name":
            logger.info("multimodal_ingest doc=%s stage=skip reason=same_name", doc_name)
            return "skipped"
        if status and status.startswith("renamed:"):
            old = status.split(":", 1)[1]
            logger.info("multimodal_ingest doc=%s stage=skip reason=duplicate_of=%s", doc_name, old)
            return f"duplicate:{old}"

    # ── Embed text chunks ─────────────────────────────────────────────────────
    text_embeddings = []
    if text_chunks:
        _progress("embedding_text", chunks=len(text_chunks))
        t0 = time.perf_counter()
        text_embeddings = clip_embed_texts(text_chunks)
        _progress("embedding_text_done", embed_seconds=round(time.perf_counter() - t0, 2))

    # ── Embed images ──────────────────────────────────────────────────────────
    image_embeddings = []
    if image_data:
        _progress("embedding_images", images=len(image_data))
        t0 = time.perf_counter()
        # Embed captions with CLIP text encoder so text queries can find images
        # by their semantic content (better for document RAG than visual encoder).
        # The original image is still stored in metadata.image_base64 for GPT-4V.
        captions = [d["caption"] for d in image_data]
        image_embeddings = clip_embed_texts(captions)
        _progress("embedding_images_done", embed_seconds=round(time.perf_counter() - t0, 2))

    # ── DB write ──────────────────────────────────────────────────────────────
    _progress("db_write", rows=len(text_chunks) + len(image_data))
    file_hash_val = text_meta_list[0].get("file_hash", "") if text_meta_list else ""
    file_size_val = text_meta_list[0].get("file_size_bytes", 0) if text_meta_list else 0

    # ── Merge text + image items and sort by page order ───────────────────────
    # Both PyPDFLoader (text) and fitz (images) use 0-based page indices so
    # they are directly comparable.  Within the same page, text comes first
    # (sort_order=0) and the image follows (sort_order=1), matching reading order.
    all_items: List[Dict[str, Any]] = []

    for text, emb, meta in zip(text_chunks, text_embeddings, text_meta_list):
        meta = dict(meta)
        if extra_meta:
            meta.update(extra_meta)
        meta["embed_model"] = _CLIP_MODEL
        meta["type"]        = "text"
        all_items.append({
            "page":       int(meta.get("page_number") or 0),
            "sort_order": 0,   # text before image on the same page
            "chunk":      text,
            "emb":        emb,
            "meta":       meta,
        })

    for img_info, emb in zip(image_data, image_embeddings):
        img_meta: Dict[str, Any] = {
            "source":          os.path.basename(file_path),
            "file_type":       "pdf",
            "file_hash":       file_hash_val,
            "file_size_bytes": file_size_val,
            "type":            "image",
            "image_id":        img_info["image_id"],
            "page_number":     img_info["page"],
            "embed_model":     _CLIP_MODEL,
            "image_base64":    img_info["image_base64"],
            "caption":         img_info["caption"],
        }
        if extra_meta:
            img_meta.update(extra_meta)
        all_items.append({
            "page":       img_info["page"],
            "sort_order": 1,   # image after text on the same page
            "chunk":      img_info["caption"],
            "emb":        emb,
            "meta":       img_meta,
        })

    # Sort by (page, sort_order) to preserve document reading order
    all_items.sort(key=lambda x: (x["page"], x["sort_order"]))

    conn = get_conn()
    try:
        with conn.cursor() as cur:
            # Remove stale records for this doc + namespace
            cur.execute(
                f"DELETE FROM {table} WHERE doc_name = %s AND namespace = %s;",
                (doc_name, namespace),
            )

            # Insert all items in page order, assigning chunk_index sequentially
            for chunk_index, item in enumerate(all_items):
                item["meta"]["chunk_index"] = chunk_index
                cur.execute(
                    f"""INSERT INTO {table}
                            (doc_name, chunk_index, chunk, embedding, metadata, namespace)
                        VALUES (%s, %s, %s, %s, %s::jsonb, %s)""",
                    (
                        doc_name,
                        chunk_index,
                        item["chunk"],
                        item["emb"],
                        json.dumps(item["meta"]),
                        namespace,
                    ),
                )
    finally:
        release_conn(conn)

    total_elapsed = time.perf_counter() - started
    logger.info(
        "multimodal_ingest doc=%s stage=done text_chunks=%d images=%d total_s=%.2f",
        doc_name, len(text_chunks), len(image_data), total_elapsed,
    )
    _progress(
        "done",
        text_chunks=len(text_chunks),
        images=len(image_data),
        total_seconds=round(total_elapsed, 2),
    )
    return {"text_chunks": len(text_chunks), "images": len(image_data)}
