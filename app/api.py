"""
FastAPI backend for Pacca Doc Store.
All business logic is accessed through these REST endpoints.
Run from repo root: uvicorn api:app --host 0.0.0.0 --port 8000 --reload
(``api.py`` at repo root loads this file; Docker uses a flat copy of ``app/``.)
"""

import os
import logging
import shutil
import tempfile
import uuid
import threading
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query
from psycopg.errors import UndefinedTable
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

from contextlib import asynccontextmanager
from db import get_conn, get_table, init_schema, reset_schema, release_conn, VALID_MODELS, list_namespaces
from ingest import ingest_file
from multimodal_ingest import multimodal_ingest_file, pdf_has_images
from retriever import rrf_search, expand_chunks_with_neighbors
from multimodal_retriever import multimodal_search
from llm import answer, multimodal_answer

logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def _lifespan(app):
    """Run schema migrations (incl. ADD COLUMN namespace) on every server start."""
    try:
        init_schema("all")
        logger.info("startup: schema migration complete")
    except Exception as exc:
        logger.warning("startup: schema migration failed — %s", exc)
    yield


app = FastAPI(title="Pacca Doc Store API", version="2.0.0", lifespan=_lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── In-memory job tracker for async ingest ────────────────────────────────────
_ingest_jobs: dict = {}

_DEFAULT_MODEL = os.getenv("EMBED_PROVIDER", "azure").strip().lower()


def _resolve_model(model: str | None) -> str:
    m = (model or _DEFAULT_MODEL).strip().lower()
    if m not in VALID_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid model '{m}'. Valid values: {VALID_MODELS}",
        )
    return m


# ══════════════════════════════════════════════════════════════════════════════
#  Schema
# ══════════════════════════════════════════════════════════════════════════════


class SchemaResetBody(BaseModel):
    """Body for destructive reset; ``confirm`` must match server constant."""
    confirm: str
    model: str = "all"   # "azure", "jina", or "all"


_RESET_CONFIRM_PHRASE = "RESET_pacca_doc_store"


@app.post("/api/schema/init")
def api_init_schema(model: str = Query(default="all")):
    """Initialize schema for one or all embedding models."""
    if model != "all" and model not in VALID_MODELS:
        raise HTTPException(status_code=400, detail=f"Invalid model. Valid: {VALID_MODELS + ['all']}")
    init_schema(model)
    return {"status": "ok", "message": f"Schema initialized (model={model})."}


@app.post("/api/schema/reset")
def api_reset_schema(body: SchemaResetBody):
    """
    Drop and recreate tables for one or all models.
    Requires JSON body: ``{"confirm": "RESET_pacca_doc_store", "model": "azure"|"jina"|"all"}``.
    """
    if body.confirm != _RESET_CONFIRM_PHRASE:
        raise HTTPException(
            status_code=400,
            detail=f'Pass confirm="{_RESET_CONFIRM_PHRASE}" to drop and recreate the table.',
        )
    if body.model != "all" and body.model not in VALID_MODELS:
        raise HTTPException(status_code=400, detail=f"Invalid model. Valid: {VALID_MODELS + ['all']}")
    reset_schema(body.model)
    return {
        "status": "ok",
        "message": f"Tables dropped and recreated (model={body.model}).",
    }


# ══════════════════════════════════════════════════════════════════════════════
#  Stats
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/api/stats")
def api_stats(model: str = Query(default="all"), namespace: Optional[str] = Query(default=None)):
    """Return document/chunk counts per model or combined, optionally filtered by namespace."""
    targets = VALID_MODELS if model == "all" else [_resolve_model(model)]
    result = {}
    conn = get_conn()
    try:
        for m in targets:
            table = get_table(m)
            try:
                with conn.cursor() as cur:
                    if namespace:
                        cur.execute(
                            f"SELECT COUNT(DISTINCT doc_name), COUNT(*) FROM {table} WHERE namespace = %s;",
                            (namespace,),
                        )
                    else:
                        cur.execute(f"SELECT COUNT(DISTINCT doc_name), COUNT(*) FROM {table};")
                    n_docs, n_chunks = cur.fetchone()
                result[m] = {"documents": n_docs, "chunks": n_chunks}
            except UndefinedTable:
                result[m] = {"documents": 0, "chunks": 0}
    finally:
        release_conn(conn)

    if model == "all":
        total_docs   = sum(v["documents"] for v in result.values())
        total_chunks = sum(v["chunks"]    for v in result.values())
        return {"documents": total_docs, "chunks": total_chunks, "by_model": result}
    else:
        r = result[targets[0]]
        return {"documents": r["documents"], "chunks": r["chunks"], "by_model": result}


# ══════════════════════════════════════════════════════════════════════════════
#  Documents — list / detail / delete
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/api/namespaces")
def api_list_namespaces(model: str = Query(default="azure")):
    """Return all distinct namespace values for the given model's table."""
    try:
        return list_namespaces(_resolve_model(model))
    except UndefinedTable:
        return []


@app.get("/api/documents")
def api_list_documents(model: str = Query(default="azure"), namespace: Optional[str] = Query(default=None)):
    table = get_table(_resolve_model(model))
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            if namespace:
                cur.execute(f"""
                    SELECT doc_name,
                           namespace,
                           COUNT(*)                          AS chunks,
                           MIN(created_at)::text             AS first_ingested,
                           MAX(created_at)::text             AS last_updated,
                           metadata->>'file_hash'            AS file_hash
                    FROM {table}
                    WHERE namespace = %s
                    GROUP BY doc_name, namespace, metadata->>'file_hash'
                    ORDER BY MAX(created_at) DESC, doc_name;
                """, (namespace,))
            else:
                cur.execute(f"""
                    SELECT doc_name,
                           namespace,
                           COUNT(*)                          AS chunks,
                           MIN(created_at)::text             AS first_ingested,
                           MAX(created_at)::text             AS last_updated,
                           metadata->>'file_hash'            AS file_hash
                    FROM {table}
                    GROUP BY doc_name, namespace, metadata->>'file_hash'
                    ORDER BY MAX(created_at) DESC, doc_name;
                """)
            rows = cur.fetchall()
        return [
            {
                "doc_name":       r[0],
                "namespace":      r[1],
                "chunks":         r[2],
                "first_ingested": r[3],
                "last_updated":   r[4],
                "file_hash":      r[5],
            }
            for r in rows
        ]
    except UndefinedTable:
        return []
    finally:
        release_conn(conn)


@app.get("/api/documents/{doc_name}/chunks")
def api_get_chunks(
    doc_name: str,
    model: str = Query(default="azure"),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    include_text: bool = Query(default=True),
):
    table = get_table(_resolve_model(model))
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT COUNT(*) FROM {table} WHERE doc_name = %s;",
                (doc_name,),
            )
            total = int(cur.fetchone()[0])
            if total == 0:
                raise HTTPException(status_code=404, detail=f"No chunks found for '{doc_name}'")

            if include_text:
                cur.execute(
                    f"""
                    SELECT chunk_index, chunk, metadata
                    FROM {table}
                    WHERE doc_name = %s
                    ORDER BY chunk_index
                    LIMIT %s OFFSET %s;
                    """,
                    (doc_name, limit, offset),
                )
                rows  = cur.fetchall()
                items = [
                    {"chunk_index": r[0], "chunk": r[1], "metadata": r[2]}
                    for r in rows
                ]
            else:
                cur.execute(
                    f"""
                    SELECT chunk_index, metadata, LEFT(chunk, 280)
                    FROM {table}
                    WHERE doc_name = %s
                    ORDER BY chunk_index
                    LIMIT %s OFFSET %s;
                    """,
                    (doc_name, limit, offset),
                )
                rows  = cur.fetchall()
                items = [
                    {"chunk_index": r[0], "metadata": r[1], "preview": r[2]}
                    for r in rows
                ]
            return {"doc_name": doc_name, "total": total, "offset": offset, "limit": limit, "items": items}
    finally:
        release_conn(conn)


@app.delete("/api/documents/{doc_name}")
def api_delete_document(
    doc_name: str,
    model: str = Query(default="azure"),
    namespace: Optional[str] = Query(default=None),
):
    table = get_table(_resolve_model(model))
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            if namespace:
                cur.execute(
                    f"DELETE FROM {table} WHERE doc_name = %s AND namespace = %s;",
                    (doc_name, namespace),
                )
            else:
                cur.execute(f"DELETE FROM {table} WHERE doc_name = %s;", (doc_name,))
            deleted = cur.rowcount
    finally:
        release_conn(conn)
    if deleted == 0:
        raise HTTPException(status_code=404, detail=f"No document '{doc_name}' found.")
    return {"status": "ok", "deleted_chunks": deleted}


@app.delete("/api/documents")
def api_clear_all(model: str = Query(default="azure")):
    """Delete ALL chunks from the specified model's table."""
    table = get_table(_resolve_model(model))
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(f"DELETE FROM {table};")
            deleted = cur.rowcount
    finally:
        release_conn(conn)
    return {"status": "ok", "deleted_chunks": deleted}


@app.get("/api/documents/names")
def api_doc_names(
    model: str = Query(default="azure"),
    namespace: Optional[str] = Query(default=None),
):
    table = get_table(_resolve_model(model))
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            if namespace:
                cur.execute(
                    f"SELECT DISTINCT doc_name FROM {table} WHERE namespace = %s ORDER BY doc_name;",
                    (namespace,),
                )
            else:
                cur.execute(f"SELECT DISTINCT doc_name FROM {table} ORDER BY doc_name;")
            names = [r[0] for r in cur.fetchall()]
        return names
    except UndefinedTable:
        return []
    finally:
        release_conn(conn)


# ══════════════════════════════════════════════════════════════════════════════
#  Upload / Ingest (async background job)
# ══════════════════════════════════════════════════════════════════════════════

def _ingest_worker(job_id: str, files_data: list, model: str, namespace: str):
    """Background thread that processes ingest jobs.

    XSD files are pre-staged together in a single tempdir using their original
    filenames so the chunker's cross-file reference resolution can see all sibling
    schemas at once. Non-XSD files keep the per-file NamedTemporaryFile flow.
    """
    job = _ingest_jobs[job_id]
    job["status"] = "running"
    logger.info("ingest_job id=%s model=%s status=running files=%d", job_id, model, len(files_data))
    results = []

    xsd_dir: Optional[str] = None
    xsd_paths: dict = {}
    if any((suffix or "").lower() == ".xsd" for _, _, _, suffix in files_data):
        xsd_dir = tempfile.mkdtemp(prefix="xsd_ingest_")
        for orig_name, _doc, file_bytes, suffix in files_data:
            if (suffix or "").lower() == ".xsd":
                staged = os.path.join(xsd_dir, orig_name)
                with open(staged, "wb") as f:
                    f.write(file_bytes)
                xsd_paths[orig_name] = staged

    try:
        for i, (orig_name, doc_name, file_bytes, suffix) in enumerate(files_data):
            job["current_file"] = orig_name
            job["completed"]    = i
            job["phase"]        = "preparing_file"
            job["phase_meta"]   = {}
            tmp_path   = None
            cleanup_tmp = False
            try:
                if (suffix or "").lower() == ".xsd" and orig_name in xsd_paths:
                    tmp_path = xsd_paths[orig_name]
                else:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                        tmp.write(file_bytes)
                        tmp_path = tmp.name
                    cleanup_tmp = True

                def _progress(stage: str, **data):
                    job["phase"]      = stage
                    job["phase_meta"] = data
                    logger.info(
                        "ingest_job id=%s file=%s phase=%s meta=%s",
                        job_id, orig_name, stage, data,
                    )

                if model == "clip":
                    result = multimodal_ingest_file(
                        tmp_path,
                        doc_name=doc_name,
                        namespace=namespace,
                        progress_cb=_progress,
                    )
                    # Normalise the dict result to a printable chunk count
                    if isinstance(result, dict):
                        result = result["text_chunks"] + result["images"]
                else:
                    result = ingest_file(tmp_path, doc_name=doc_name, model=model, namespace=namespace, progress_cb=_progress)
            except Exception as e:
                logger.exception("Ingest failed for file=%s doc=%s model=%s", orig_name, doc_name, model)
                result = f"error:{e}"
            finally:
                if cleanup_tmp and tmp_path:
                    try:
                        os.unlink(tmp_path)
                    except Exception:
                        pass
            results.append({"file": orig_name, "doc_name": doc_name, "result": result})
            job["completed"]  = i + 1
            job["results"]    = results
            job["phase"]      = "file_done"
            job["phase_meta"] = {"result": result}
    finally:
        if xsd_dir:
            shutil.rmtree(xsd_dir, ignore_errors=True)

    job["status"] = "done"
    job["phase"]  = "done"
    logger.info("ingest_job id=%s status=done completed=%d/%d", job_id, job["completed"], job["total"])


@app.post("/api/upload")
async def api_upload(
    files: list[UploadFile] = File(...),
    doc_name: Optional[str] = Form(None),
    embed_model: str = Form(default="azure"),
    namespace: str = Form(default="default"),
):
    """Upload one or more files. Starts a background ingest job and returns a job_id."""
    model = _resolve_model(embed_model)
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")
    namespace = namespace.strip() or "default"

    files_data = []
    for f in files:
        content = await f.read()
        suffix  = os.path.splitext(f.filename)[1]
        name    = (doc_name or f.filename) if len(files) == 1 else f.filename
        files_data.append((f.filename, name, content, suffix))

    job_id = str(uuid.uuid4())
    _ingest_jobs[job_id] = {
        "status":       "starting",
        "model":        model,
        "namespace":    namespace,
        "total":        len(files_data),
        "completed":    0,
        "current_file": "",
        "phase":        "queued",
        "phase_meta":   {},
        "results":      [],
    }

    t = threading.Thread(target=_ingest_worker, args=(job_id, files_data, model, namespace), daemon=True)
    t.start()
    logger.info("ingest_job id=%s model=%s namespace=%s status=starting files=%d", job_id, model, namespace, len(files_data))

    return {"job_id": job_id, "model": model, "namespace": namespace, "total_files": len(files_data), "status": "starting"}


@app.get("/api/upload/status/{job_id}")
def api_upload_status(job_id: str):
    if job_id.startswith(":"):
        raise HTTPException(
            status_code=400,
            detail=(
                "Path variable looks unresolved (':job_id'). Replace it with a real id, "
                "e.g. /api/upload/status/25a1d189-50b1-4503-9c21-251c8cf1789d"
            ),
        )
    job = _ingest_jobs.get(job_id)
    if not job:
        raise HTTPException(
            status_code=404,
            detail={
                "message":          "Job not found.",
                "requested_job_id": job_id,
                "known_job_ids":    list(_ingest_jobs.keys())[-10:],
            },
        )
    return job


# ══════════════════════════════════════════════════════════════════════════════
#  Search + Answer
# ══════════════════════════════════════════════════════════════════════════════

# Chunks with an RRF score below this threshold are considered irrelevant and
# excluded from the LLM context to prevent hallucinations from weak matches.
_MIN_RRF_SCORE = float(os.getenv("MIN_RRF_SCORE", "0.005"))


class SearchRequest(BaseModel):
    query:       str
    model:       str  = "azure"
    top_k:       int  = 5
    namespace:   Optional[str]       = None
    filter_docs: Optional[list[str]] = None


def _filter_by_relevance(hits: list, min_score: float = _MIN_RRF_SCORE) -> list:
    """Remove chunks whose RRF score is below the minimum relevance threshold."""
    return [h for h in hits if h.get("score", 0) >= min_score]


@app.post("/api/search")
def api_search(req: SearchRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    model = _resolve_model(req.model)

    # Warn if the target table has no documents
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            table = get_table(model)
            cur.execute(f"SELECT EXISTS (SELECT 1 FROM {table} LIMIT 1);")
            has_rows = cur.fetchone()[0]
    except Exception:
        has_rows = True  # assume populated if check fails
    finally:
        release_conn(conn)

    if not has_rows:
        return {
            "answer": (
                f"⚠️ The {model} table is empty — no documents have been ingested with "
                f"model='{model}' yet. Please upload documents using this model first, "
                f"or switch to a different model."
            ),
            "chunks": [],
            "model":  model,
        }

    hits  = rrf_search(
        req.query,
        model=model,
        top_k=req.top_k,
        namespace=req.namespace,
        filter_docs=req.filter_docs,
    )

    relevant = _filter_by_relevance(hits)
    if not relevant:
        return {
            "answer": "No sufficiently relevant context was found for this query in the indexed documents.",
            "chunks": hits,
            "model":  model,
        }

    # Model-mismatch warning: check if docs were embedded with a different model
    mismatch_warning = ""
    if relevant:
        first_meta = relevant[0].get("metadata") or {}
        embed_model = first_meta.get("embed_model", "")
        if embed_model and embed_model != model:
            mismatch_warning = (
                f"⚠️ Warning: These documents were embedded with model='{embed_model}' "
                f"but you are searching with model='{model}'. This may produce poor results. "
                f"Re-ingest the documents with model='{model}' or switch your search model "
                f"to '{embed_model}'.\n\n"
            )

    # Expand each chunk with its N-1/N+1 neighbors for fuller context
    enriched = expand_chunks_with_neighbors(relevant, model=model)

    ans = answer(req.query, enriched)

    return {
        "answer": mismatch_warning + ans,
        "chunks": hits,
        "model":  model,
    }


class MultimodalSearchRequest(BaseModel):
    query:       str
    top_k:       int  = 5
    namespace:   Optional[str]       = None
    filter_docs: Optional[list[str]] = None
    type_filter: Optional[str]       = None  # "text", "image", or None for both


@app.post("/api/search/multimodal")
def api_search_multimodal(req: MultimodalSearchRequest):
    """Hybrid multimodal search over the CLIP table (text + image chunks)."""
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    # Warn if the CLIP table has no documents
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            table = get_table("clip")
            cur.execute(f"SELECT EXISTS (SELECT 1 FROM {table} LIMIT 1);")
            has_rows = cur.fetchone()[0]
    except Exception:
        has_rows = True
    finally:
        release_conn(conn)

    if not has_rows:
        return {
            "answer": (
                "⚠️ The CLIP table is empty — no documents have been ingested with "
                "model='clip' yet. Please upload documents using the CLIP model first."
            ),
            "chunks": [],
            "model":  "clip",
        }

    hits = multimodal_search(
        req.query,
        top_k=req.top_k,
        namespace=req.namespace,
        filter_docs=req.filter_docs,
        type_filter=req.type_filter,
    )

    relevant = _filter_by_relevance(hits)
    if not relevant:
        return {
            "answer": "No sufficiently relevant context was found for this query in the indexed documents.",
            "chunks": hits,
            "model":  "clip",
        }

    # Expand text chunks with surrounding context
    enriched = expand_chunks_with_neighbors(relevant, model="clip")

    ans = multimodal_answer(req.query, enriched)

    return {
        "answer": ans,
        "chunks": hits,
        "model":  "clip",
    }


@app.post("/api/detect")
async def api_detect(file: UploadFile = File(...)):
    """
    Inspect an uploaded PDF and report whether it contains embedded images.
    The UI uses this to suggest the CLIP (multimodal) model to the user.
    """
    suffix = os.path.splitext(file.filename)[1].lower()
    if suffix != ".pdf":
        return {
            "has_images": False,
            "suggestion": "azure",
            "reason": "Not a PDF — image detection only applies to PDFs.",
        }

    content = await file.read()
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(content)
        tmp_path = tmp.name
    try:
        has_imgs = pdf_has_images(tmp_path)
    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass

    return {
        "has_images": has_imgs,
        "suggestion": "clip" if has_imgs else "azure",
        "reason": (
            "PDF contains embedded images — CLIP multimodal model recommended."
            if has_imgs
            else "PDF appears text-only — Azure or Jina model recommended."
        ),
    }


# ══════════════════════════════════════════════════════════════════════════════
#  Health
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/api/health")
def health():
    return {"status": "ok"}
