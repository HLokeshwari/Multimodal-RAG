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

from db import get_conn, init_schema, reset_schema, release_conn
from ingest import ingest_file
from retriever import rrf_search
from llm import answer

app = FastAPI(title="Pacca Doc Store API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
logger = logging.getLogger("uvicorn.error")

# ── In-memory job tracker for async ingest ────────────────────────────────────
_ingest_jobs: dict = {}


# ══════════════════════════════════════════════════════════════════════════════
#  Schema
# ══════════════════════════════════════════════════════════════════════════════


class SchemaResetBody(BaseModel):
    """Body for destructive reset; ``confirm`` must match server constant."""

    confirm: str


_RESET_CONFIRM_PHRASE = "RESET_RAG_CHUNKS"


@app.post("/api/schema/init")
def api_init_schema():
    init_schema()
    return {"status": "ok", "message": "Schema initialized."}


@app.post("/api/schema/reset")
def api_reset_schema(body: SchemaResetBody):
    """
    Drop ``rag_chunks`` (all data) and recreate with current ``EMBED_DIM``.
    Requires JSON body: ``{"confirm": "RESET_RAG_CHUNKS"}``.
    """
    if body.confirm != _RESET_CONFIRM_PHRASE:
        raise HTTPException(
            status_code=400,
            detail=f'Pass confirm="{_RESET_CONFIRM_PHRASE}" to drop and recreate the table.',
        )
    reset_schema()
    return {
        "status": "ok",
        "message": "Table rag_chunks dropped and recreated with current EMBED_DIM.",
    }


# ══════════════════════════════════════════════════════════════════════════════
#  Stats
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/api/stats")
def api_stats():
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(DISTINCT doc_name), COUNT(*) FROM rag_chunks;")
            n_docs, n_chunks = cur.fetchone()
        return {"documents": n_docs, "chunks": n_chunks}
    except UndefinedTable:
        return {"documents": 0, "chunks": 0}
    finally:
        release_conn(conn)


# ══════════════════════════════════════════════════════════════════════════════
#  Documents — list / detail / delete
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/api/documents")
def api_list_documents():
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT doc_name,
                       COUNT(*)                          AS chunks,
                       MIN(created_at)::text             AS first_ingested,
                       MAX(created_at)::text             AS last_updated,
                       metadata->>'file_hash'            AS file_hash
                FROM rag_chunks
                GROUP BY doc_name, metadata->>'file_hash'
                ORDER BY MAX(created_at) DESC, doc_name;
            """)
            rows = cur.fetchall()
        return [
            {
                "doc_name": r[0],
                "chunks": r[1],
                "first_ingested": r[2],
                "last_updated": r[3],
                "file_hash": r[4],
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
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    include_text: bool = Query(default=True),
):
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) FROM rag_chunks WHERE doc_name = %s;",
                (doc_name,),
            )
            total = int(cur.fetchone()[0])
            if total == 0:
                raise HTTPException(status_code=404, detail=f"No chunks found for '{doc_name}'")

            if include_text:
                cur.execute(
                    """
                    SELECT chunk_index, chunk, metadata
                    FROM rag_chunks
                    WHERE doc_name = %s
                    ORDER BY chunk_index
                    LIMIT %s OFFSET %s;
                    """,
                    (doc_name, limit, offset),
                )
                rows = cur.fetchall()
                items = [
                    {"chunk_index": r[0], "chunk": r[1], "metadata": r[2]}
                    for r in rows
                ]
            else:
                cur.execute(
                    """
                    SELECT chunk_index, metadata, LEFT(chunk, 280)
                    FROM rag_chunks
                    WHERE doc_name = %s
                    ORDER BY chunk_index
                    LIMIT %s OFFSET %s;
                    """,
                    (doc_name, limit, offset),
                )
                rows = cur.fetchall()
                items = [
                    {"chunk_index": r[0], "metadata": r[1], "preview": r[2]}
                    for r in rows
                ]
            return {"doc_name": doc_name, "total": total, "offset": offset, "limit": limit, "items": items}
    finally:
        release_conn(conn)


@app.delete("/api/documents/{doc_name}")
def api_delete_document(doc_name: str):
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM rag_chunks WHERE doc_name = %s;", (doc_name,))
            deleted = cur.rowcount
    finally:
        release_conn(conn)
    if deleted == 0:
        raise HTTPException(status_code=404, detail=f"No document '{doc_name}' found.")
    return {"status": "ok", "deleted_chunks": deleted}


@app.delete("/api/documents")
def api_clear_all():
    """Delete ALL chunks from the table."""
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM rag_chunks;")
            deleted = cur.rowcount
    finally:
        release_conn(conn)
    return {"status": "ok", "deleted_chunks": deleted}


@app.get("/api/documents/names")
def api_doc_names():
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT DISTINCT doc_name FROM rag_chunks ORDER BY doc_name;")
            names = [r[0] for r in cur.fetchall()]
        return names
    except UndefinedTable:
        return []
    finally:
        release_conn(conn)


# ══════════════════════════════════════════════════════════════════════════════
#  Upload / Ingest (async background job)
# ══════════════════════════════════════════════════════════════════════════════

def _ingest_worker(job_id: str, files_data: list):
    """Background thread that processes ingest jobs.

    XSD files are pre-staged together in a single tempdir using their original
    filenames so the chunker's cross-file reference resolution can see all sibling
    schemas at once. Non-XSD files keep the per-file NamedTemporaryFile flow.
    """
    job = _ingest_jobs[job_id]
    job["status"] = "running"
    logger.info("ingest_job id=%s status=running files=%d", job_id, len(files_data))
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
            job["completed"] = i
            job["phase"] = "preparing_file"
            job["phase_meta"] = {}
            tmp_path = None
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
                    job["phase"] = stage
                    job["phase_meta"] = data
                    logger.info("ingest_job id=%s file=%s phase=%s meta=%s", job_id, orig_name, stage, data)

                result = ingest_file(tmp_path, doc_name=doc_name, progress_cb=_progress)
            except Exception as e:
                logger.exception("Ingest failed for file=%s doc=%s", orig_name, doc_name)
                result = f"error:{e}"
            finally:
                if cleanup_tmp and tmp_path:
                    try:
                        os.unlink(tmp_path)
                    except Exception:
                        pass
            results.append({"file": orig_name, "doc_name": doc_name, "result": result})
            job["completed"] = i + 1
            job["results"] = results
            job["phase"] = "file_done"
            job["phase_meta"] = {"result": result}
    finally:
        if xsd_dir:
            shutil.rmtree(xsd_dir, ignore_errors=True)

    job["status"] = "done"
    job["phase"] = "done"
    logger.info("ingest_job id=%s status=done completed=%d/%d", job_id, job["completed"], job["total"])


@app.post("/api/upload")
async def api_upload(
    files: list[UploadFile] = File(...),
    doc_name: Optional[str] = Form(None),
):
    """Upload one or more files. Starts a background ingest job and returns a job_id."""
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    files_data = []
    for f in files:
        content = await f.read()
        suffix = os.path.splitext(f.filename)[1]
        name = (doc_name or f.filename) if len(files) == 1 else f.filename
        files_data.append((f.filename, name, content, suffix))

    job_id = str(uuid.uuid4())
    _ingest_jobs[job_id] = {
        "status": "starting",
        "total": len(files_data),
        "completed": 0,
        "current_file": "",
        "phase": "queued",
        "phase_meta": {},
        "results": [],
    }

    t = threading.Thread(target=_ingest_worker, args=(job_id, files_data), daemon=True)
    t.start()
    logger.info("ingest_job id=%s status=starting files=%d", job_id, len(files_data))

    return {"job_id": job_id, "total_files": len(files_data), "status": "starting"}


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
                "message": "Job not found.",
                "requested_job_id": job_id,
                "known_job_ids": list(_ingest_jobs.keys())[-10:],
            },
        )
    return job


# ══════════════════════════════════════════════════════════════════════════════
#  Search + Answer
# ══════════════════════════════════════════════════════════════════════════════

class SearchRequest(BaseModel):
    query: str
    top_k: int = 5
    filter_docs: list[str] | None = None


@app.post("/api/search")
def api_search(req: SearchRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    hits = rrf_search(req.query, top_k=req.top_k)

    if req.filter_docs:
        hits = [h for h in hits if h["doc_name"] in req.filter_docs]

    ans = answer(req.query, hits)

    return {
        "answer": ans,
        "chunks": hits,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  Health
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/api/health")
def health():
    return {"status": "ok"}
