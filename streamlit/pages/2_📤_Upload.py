import os
import time
import streamlit as st
import requests
from ui_utils import show_ingest_status

API_BASE = os.getenv("API_BASE", "http://localhost:8001/rag")
_SCHEMA_RESET_PHRASE = "RESET_pacca_doc_store"

MODELS = {
    "azure": "☁️ Azure text-embedding-3-large (3072 dims)",
    "jina":  "🤖 JinaAI jina-embeddings-v3 (1024 dims)",
    "clip":  "🖼️ CLIP clip-vit-base-patch32 (512 dims) — Multimodal (text + images)",
}

st.set_page_config(page_title="Upload — Pacca Doc Store", layout="wide", page_icon="📤")
show_ingest_status()

st.title("📤 Upload & Ingest")
st.caption("Upload PDF, DOCX, TXT, Markdown, or XSD files. Ingestion runs in the background — feel free to navigate away.")
st.divider()


# ── Schema init ───────────────────────────────────────────────────────────────
with st.expander("⚙️ Database Setup", expanded=False):
    st.write("Initialize or verify tables and indexes for both embedding models.")

    schema_model = st.radio(
        "Initialize schema for",
        options=["all", "azure", "jina", "clip"],
        format_func=lambda m: "🔄 All models" if m == "all" else MODELS.get(m, m),
        horizontal=True,
        key="schema_init_model",
    )
    if st.button("Initialize / Verify Schema"):
        with st.spinner("Running schema init…"):
            resp = requests.post(
                f"{API_BASE}/api/schema/init",
                params={"model": schema_model},
                timeout=30,
            )
            resp.raise_for_status()
        st.success(resp.json().get("message", "Schema is ready."))

    st.divider()
    st.warning(
        "**Reset schema** drops the selected table (all documents and vectors), "
        "then recreates it. Use this after changing embedding model or vector width."
    )
    reset_model = st.radio(
        "Reset schema for",
        options=["all", "azure", "jina", "clip"],
        format_func=lambda m: "🔄 All models (DANGER)" if m == "all" else MODELS.get(m, m),
        horizontal=True,
        key="schema_reset_model",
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
                    json={"confirm": _SCHEMA_RESET_PHRASE, "model": reset_model},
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
        total     = job.get("total", 1)
        completed = job.get("completed", 0)
        current   = job.get("current_file", "")
        phase     = job.get("phase", "running")
        phase_meta = job.get("phase_meta", {}) or {}
        job_model  = job.get("model", "azure")
        pct = completed / total if total else 0
        st.progress(pct, text=f"Processing **{current}** ({completed} / {total} files)…")
        st.caption(f"Stage: `{phase}` · Model: `{job_model}`")
        if phase_meta:
            st.caption(f"Details: `{phase_meta}`")
        st.info("You can navigate to other pages — ingestion continues in the background.")
        time.sleep(2)
        st.rerun()

    elif job.get("status") == "done":
        st.subheader("✅ Ingest Complete")
        any_error = False
        for r in job.get("results", []):
            result = r.get("result")
            orig   = r.get("file", "")
            doc    = r.get("doc_name", "")
            if result == "skipped":
                st.info(f"**{orig}** — already up to date, skipped.")
            elif isinstance(result, str) and result.startswith("duplicate:"):
                old = result.split(":", 1)[1]
                st.warning(f"**{orig}** — duplicate of `{old}`, not stored.")
            elif isinstance(result, str) and result.startswith("error:"):
                any_error = True
                err_msg = result[6:]
                # Detect Jina model not found (offline mode or missing cache)
                if "offline" in err_msg.lower() or "cannot load" in err_msg.lower() or "OSError" in err_msg:
                    st.error(
                        f"**{orig}** — Jina model not available in container cache. "
                        f"Re-deploy the API image (the model is pre-downloaded during Docker build). "
                        f"Raw error: `{err_msg}`"
                    )
                else:
                    st.error(f"**{orig}** — {err_msg}")
            elif result == 0:
                st.warning(f"**{orig}** — no chunks extracted.")
            else:
                st.success(f"**{orig}** → `{doc}` — {result} chunks ingested.")

        if any_error:
            st.info("💡 If you see a Jina model error, check the API container logs in Azure Portal → pacca-api-dev → Log stream.")

        if st.button("Clear results & upload more"):
            st.session_state.ingest_job_id = None
            st.rerun()
        st.divider()

    elif job.get("status") not in ("starting", "running", "done"):
        # Job is in an unexpected state (e.g. "error") — clear it so the upload form is visible.
        st.warning(f"Previous ingest job `{job_id}` has status `{job.get('status')}`. Clearing stale job.")
        st.session_state.ingest_job_id = None
        job_id = None
        st.rerun()

# ── File uploader ─────────────────────────────────────────────────────────────
if not job_id or (job_id and job.get("status") == "done"):
    st.subheader("Upload Files")

    # Model selector
    embed_model = st.radio(
        "**Embedding model**",
        options=list(MODELS.keys()),
        format_func=lambda m: MODELS[m],
        horizontal=True,
        key="upload_embed_model",
        help="Documents are stored in the table for the selected model. Use the same model when searching.",
    )

    # Namespace selector
    namespace_input = st.text_input(
        "**Namespace**",
        value="default",
        placeholder="e.g. patient-data, formulary, default",
        help="Tag documents with a namespace so you can scope searches to a specific collection.",
        key="upload_namespace",
    ).strip() or "default"

    uploaded_files = st.file_uploader(
        "Drop one or more files here",
        type=["pdf", "docx", "txt", "md", "xsd"],
        accept_multiple_files=True,
    )

    # ── Auto-detect: check if any uploaded PDF has images ─────────────────────
    if uploaded_files:
        pdf_files = [f for f in uploaded_files if f.name.lower().endswith(".pdf")]
        if pdf_files and embed_model == "clip":
            with st.spinner("Scanning PDF(s) for embedded images…"):
                for pdf_file in pdf_files:
                    try:
                        detect_resp = requests.post(
                            f"{API_BASE}/api/detect",
                            files=[("file", (pdf_file.name, pdf_file.getvalue(), "application/pdf"))],
                            timeout=30,
                        )
                        if detect_resp.status_code == 200:
                            det = detect_resp.json()
                            if det.get("has_images"):
                                st.info(
                                    f"🖼️ **{pdf_file.name}** contains embedded images — "
                                    f"CLIP will index both text and images."
                                )
                    except Exception:
                        pass  # detection is advisory — never block upload

    if uploaded_files:
        st.caption(f"{len(uploaded_files)} file(s) selected — namespace: `{namespace_input}`")

        custom_name = None
        if len(uploaded_files) == 1:
            custom_name = st.text_input(
                "Document name (leave blank to use filename)",
                value="",
                placeholder=uploaded_files[0].name,
            ).strip() or None

        if st.button("🚀 Ingest All", type="primary"):
            files_payload = [
                ("files", (f.name, f.getvalue(), f.type or "application/octet-stream"))
                for f in uploaded_files
            ]
            data = {"embed_model": embed_model, "namespace": namespace_input}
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

col_model, col_ns = st.columns([2, 2])
with col_model:
    view_model = st.radio(
        "Show documents for",
        options=list(MODELS.keys()),
        format_func=lambda m: MODELS[m],
        horizontal=True,
        key="doc_list_model",
    )

try:
    namespaces_resp = requests.get(
        f"{API_BASE}/api/namespaces",
        params={"model": view_model},
        timeout=30,
    ).json()
except Exception:
    namespaces_resp = []

with col_ns:
    filter_ns = st.selectbox(
        "Filter by namespace",
        options=[""] + namespaces_resp,
        format_func=lambda v: "All namespaces" if v == "" else v,
        key="doc_list_ns",
    )

try:
    params = {"model": view_model}
    if filter_ns:
        params["namespace"] = filter_ns
    _resp = requests.get(
        f"{API_BASE}/api/documents",
        params=params,
        timeout=30,
    )
    if not _resp.ok:
        st.warning(f"Could not load indexed docs: API returned {_resp.status_code} — {_resp.text[:200] or '(empty response — container may be restarting)'}")
        docs = []
    else:
        docs = _resp.json()
    if docs:
        import pandas as pd
        df = pd.DataFrame(docs)[["namespace", "doc_name", "chunks", "last_updated"]]
        df.columns = ["Namespace", "Document", "Chunks", "Last Updated"]
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info(f"No documents ingested yet for **{MODELS[view_model]}**.")
except Exception as e:
    st.warning(f"Could not load indexed docs: {e}")
