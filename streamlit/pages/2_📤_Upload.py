import os
import time
import streamlit as st
import requests
from ui_utils import show_ingest_status

API_BASE = os.getenv("API_BASE", "http://localhost:8001")
_SCHEMA_RESET_PHRASE = "RESET_RAG_CHUNKS"

st.set_page_config(page_title="Upload — Pacca Doc Store", layout="wide", page_icon="📤")
show_ingest_status()

st.title("📤 Upload & Ingest")
st.caption("Upload PDF, DOCX, TXT, or Markdown files. Ingestion runs in the background — feel free to navigate away.")
st.divider()


# ── Schema init ───────────────────────────────────────────────────────────────
with st.expander("⚙️ Database Setup", expanded=False):
    st.write("Initialize or verify the `rag_chunks` table and indexes.")
    if st.button("Initialize / Verify Schema"):
        with st.spinner("Running schema init…"):
            resp = requests.post(f"{API_BASE}/api/schema/init", timeout=30)
            resp.raise_for_status()
        st.success("Schema is ready.")

    st.divider()
    st.warning(
        "**Reset schema** drops the entire `rag_chunks` table (all documents and vectors), "
        "then recreates it using **EMBED_DIM** from the API process environment. "
        "Use this after changing embedding model or vector width."
    )
    reset_confirm = st.text_input(
        f"Type `{_SCHEMA_RESET_PHRASE}` to enable reset",
        key="schema_reset_confirm",
        placeholder=_SCHEMA_RESET_PHRASE,
    )
    if st.button("Drop table & recreate schema", type="primary"):
        if reset_confirm.strip() != _SCHEMA_RESET_PHRASE:
            st.error("Confirmation phrase does not match.")
        else:
            with st.spinner("Resetting database schema…"):
                resp = requests.post(
                    f"{API_BASE}/api/schema/reset",
                    json={"confirm": _SCHEMA_RESET_PHRASE},
                    timeout=120,
                )
            if resp.status_code == 200:
                st.success(resp.json().get("message", "Schema reset complete."))
            else:
                st.error(f"Reset failed ({resp.status_code}): {resp.text}")

st.divider()

# ── Poll active job ───────────────────────────────────────────────────────────
job_id = st.session_state.get("ingest_job_id")

if job_id:
    try:
        job = requests.get(f"{API_BASE}/api/upload/status/{job_id}", timeout=30).json()
    except Exception:
        job = {"status": "error", "results": []}

    if job.get("status") in ("starting", "running"):
        st.subheader("⏳ Ingest in Progress")
        total = job.get("total", 1)
        completed = job.get("completed", 0)
        current = job.get("current_file", "")
        phase = job.get("phase", "running")
        phase_meta = job.get("phase_meta", {}) or {}
        pct = completed / total if total else 0
        st.progress(pct, text=f"Processing **{current}** ({completed} / {total} files)…")
        st.caption(f"Stage: `{phase}`")
        if phase_meta:
            st.caption(f"Details: `{phase_meta}`")
        st.info("You can navigate to other pages — ingestion continues in the background.")
        time.sleep(2)
        st.rerun()

    elif job.get("status") == "done":
        st.subheader("✅ Ingest Complete")
        for r in job.get("results", []):
            result = r.get("result")
            orig = r.get("file", "")
            doc = r.get("doc_name", "")
            if result == "skipped":
                st.info(f"**{orig}** — already up to date, skipped.")
            elif isinstance(result, str) and result.startswith("duplicate:"):
                old = result.split(":", 1)[1]
                st.warning(f"**{orig}** — duplicate of `{old}`, not stored.")
            elif isinstance(result, str) and result.startswith("error:"):
                st.error(f"**{orig}** — {result[6:]}")
            elif result == 0:
                st.warning(f"**{orig}** — no chunks extracted.")
            else:
                st.success(f"**{orig}** → `{doc}` — {result} chunks ingested.")

        if st.button("Clear results & upload more"):
            st.session_state.ingest_job_id = None
            st.rerun()
        st.divider()

# ── File uploader ─────────────────────────────────────────────────────────────
if not job_id or (job_id and job.get("status") == "done"):
    st.subheader("Upload Files")
    uploaded_files = st.file_uploader(
        "Drop one or more files here",
        type=["pdf", "docx", "txt", "md", "xsd"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        st.caption(f"{len(uploaded_files)} file(s) selected")

        custom_name = None
        if len(uploaded_files) == 1:
            custom_name = st.text_input(
                "Document name (leave blank to use filename)",
                value="",
                placeholder=uploaded_files[0].name,
            ).strip() or None

        if st.button("🚀 Ingest All", type="primary"):
            # Send files to the API
            files_payload = [
                ("files", (f.name, f.getvalue(), f.type or "application/octet-stream"))
                for f in uploaded_files
            ]
            data = {}
            if custom_name and len(uploaded_files) == 1:
                data["doc_name"] = custom_name

            try:
                resp = requests.post(
                    f"{API_BASE}/api/upload",
                    files=files_payload,
                    data=data,
                    timeout=30,
                )
                resp.raise_for_status()
                result = resp.json()
                st.session_state.ingest_job_id = result["job_id"]
                st.rerun()
            except Exception as e:
                st.error(f"Upload failed: {e}")

# ── Currently indexed docs ─────────────────────────────────────────────────────
st.divider()
st.subheader("Currently Indexed Documents")

try:
    docs = requests.get(f"{API_BASE}/api/documents", timeout=30).json()
    if docs:
        import pandas as pd
        df = pd.DataFrame(docs)[["doc_name", "chunks", "last_updated"]]
        df.columns = ["Document", "Chunks", "Last Updated"]
        st.dataframe(df, width="stretch", hide_index=True)
    else:
        st.info("No documents yet.")
except Exception as e:
    st.warning(f"Could not load indexed docs: {e}")
