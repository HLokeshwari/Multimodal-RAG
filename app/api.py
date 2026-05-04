"""
FastAPI backend for Pacca Doc Store.
All business logic is accessed through these REST endpoints.
Run from repo root: uvicorn api:app --host 0.0.0.0 --port 8000 --reload
(``api.py`` at repo root loads this file; Docker uses a flat copy of ``app/``.)
"""

import os
import tempfile
import uuid
import threading
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

from db import get_conn, init_schema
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

# ── In-memory job tracker for async ingest ────────────────────────────────────
_ingest_jobs: dict = {}


# ══════════════════════════════════════════════════════════════════════════════
#  Schema
# ══════════════════════════════════════════════════════════════════════════════

@app.post("/api/schema/init")
def api_init_schema():
    init_schema()
    return {"status": "ok", "message": "Schema initialized."}


# ══════════════════════════════════════════════════════════════════════════════
#  Stats
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/api/stats")
def api_stats():
    conn = get_conn()
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(DISTINCT doc_name), COUNT(*) FROM rag_chunks;")
        n_docs, n_chunks = cur.fetchone()
    conn.close()
    return {"documents": n_docs, "chunks": n_chunks}


# ══════════════════════════════════════════════════════════════════════════════
#  Documents — list / detail / delete
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/api/documents")
def api_list_documents():
    conn = get_conn()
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
    conn.close()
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


@app.get("/api/documents/{doc_name}/chunks")
def api_get_chunks(doc_name: str):
    conn = get_conn()
    with conn.cursor() as cur:
        cur.execute(
            "SELECT chunk_index, chunk, metadata FROM rag_chunks "
            "WHERE doc_name = %s ORDER BY chunk_index;",
            (doc_name,),
        )
        rows = cur.fetchall()
    conn.close()
    if not rows:
        raise HTTPException(status_code=404, detail=f"No chunks found for '{doc_name}'")
    return [
        {"chunk_index": r[0], "chunk": r[1], "metadata": r[2]}
        for r in rows
    ]


@app.delete("/api/documents/{doc_name}")
def api_delete_document(doc_name: str):
    conn = get_conn()
    with conn.cursor() as cur:
        cur.execute("DELETE FROM rag_chunks WHERE doc_name = %s;", (doc_name,))
        deleted = cur.rowcount
    conn.close()
    if deleted == 0:
        raise HTTPException(status_code=404, detail=f"No document '{doc_name}' found.")
    return {"status": "ok", "deleted_chunks": deleted}


@app.delete("/api/documents")
def api_clear_all():
    """Delete ALL chunks from the table."""
    conn = get_conn()
    with conn.cursor() as cur:
        cur.execute("DELETE FROM rag_chunks;")
        deleted = cur.rowcount
    conn.close()
    return {"status": "ok", "deleted_chunks": deleted}


@app.get("/api/documents/names")
def api_doc_names():
    conn = get_conn()
    with conn.cursor() as cur:
        cur.execute("SELECT DISTINCT doc_name FROM rag_chunks ORDER BY doc_name;")
        names = [r[0] for r in cur.fetchall()]
    conn.close()
    return names


# ══════════════════════════════════════════════════════════════════════════════
#  Upload / Ingest (async background job)
# ══════════════════════════════════════════════════════════════════════════════

def _ingest_worker(job_id: str, files_data: list):
    """Background thread that processes ingest jobs."""
    job = _ingest_jobs[job_id]
    job["status"] = "running"
    results = []
    for i, (orig_name, doc_name, file_bytes, suffix) in enumerate(files_data):
        job["current_file"] = orig_name
        job["completed"] = i
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(file_bytes)
                tmp_path = tmp.name
            result = ingest_file(tmp_path, doc_name=doc_name)
        except Exception as e:
            result = f"error:{e}"
        finally:
            if tmp_path:
                try:
                    os.unlink(tmp_path)
                except Exception:
                    pass
        results.append({"file": orig_name, "doc_name": doc_name, "result": result})
        job["completed"] = i + 1
        job["results"] = results
    job["status"] = "done"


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
        "results": [],
    }

    t = threading.Thread(target=_ingest_worker, args=(job_id, files_data), daemon=True)
    t.start()

    return {"job_id": job_id, "total_files": len(files_data), "status": "starting"}


@app.get("/api/upload/status/{job_id}")
def api_upload_status(job_id: str):
    job = _ingest_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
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
