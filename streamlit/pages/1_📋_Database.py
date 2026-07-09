import streamlit as st
import requests
import pandas as pd
from ui_utils import show_ingest_status

import os
API_BASE = os.getenv("API_BASE", "http://localhost:8001/rag")

MODELS = {
    "azure": "☁️ Azure text-embedding-3-large (3072 dims)",
    "jina":  "🤖 JinaAI jina-embeddings-v3 (1024 dims)",
    "clip":  "🖼️ CLIP clip-vit-base-patch32 (512 dims) — Multimodal",
}

st.set_page_config(page_title="Database — Pacca Doc Store", layout="wide", page_icon="📋")
show_ingest_status()
st.title("📋 Database")
st.caption("Browse indexed documents, inspect chunks, and delete records.")

# ── Model selector ────────────────────────────────────────────────────────────
selected_model = st.radio(
    "View data for embedding model",
    options=list(MODELS.keys()),
    format_func=lambda m: MODELS[m],
    horizontal=True,
    key="db_model",
)

# ── Top stats bar ─────────────────────────────────────────────────────────────
try:
    r = requests.get(
        f"{API_BASE}/api/stats",
        params={"model": "all"},
        timeout=30,
    )
    r.raise_for_status()
    stats_all = r.json()
except Exception as e:
    st.error(f"Cannot reach API: {e}")
    st.stop()

if "by_model" not in stats_all:
    st.error(f"Unexpected /api/stats payload: {stats_all!r}")
    st.stop()

by_model = stats_all.get("by_model", {})
azure_stats = by_model.get("azure", {"documents": 0, "chunks": 0})
jina_stats  = by_model.get("jina",  {"documents": 0, "chunks": 0})
clip_stats  = by_model.get("clip",  {"documents": 0, "chunks": 0})

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("☁️ Azure Docs",    azure_stats["documents"])
c2.metric("☁️ Azure Chunks",  azure_stats["chunks"])
c3.metric("🤖 Jina Docs",     jina_stats["documents"])
c4.metric("🤖 Jina Chunks",   jina_stats["chunks"])
c5.metric("🖼️ CLIP Docs",     clip_stats["documents"])
c6.metric("🖼️ CLIP Chunks",   clip_stats["chunks"])
st.divider()

# ── Document table ────────────────────────────────────────────────────────────
st.subheader(f"Indexed Documents — {MODELS[selected_model]}")

try:
    all_ns = requests.get(
        f"{API_BASE}/api/namespaces",
        params={"model": selected_model},
        timeout=30,
    ).json()
except Exception:
    all_ns = []

filter_ns = st.selectbox(
    "Filter by namespace",
    options=[""] + all_ns,
    format_func=lambda v: "All namespaces" if v == "" else v,
    key="db_ns_filter",
)

try:
    doc_params = {"model": selected_model}
    if filter_ns:
        doc_params["namespace"] = filter_ns
    docs = requests.get(
        f"{API_BASE}/api/documents",
        params=doc_params,
        timeout=30,
    ).json()
except Exception as e:
    st.error(f"Failed to load documents: {e}")
    st.stop()

if not docs:
    st.info(f"No documents ingested yet for **{MODELS[selected_model]}**. Go to Upload page to add files.")
    st.stop()

df = pd.DataFrame(docs)
df["file_hash"] = df["file_hash"].apply(lambda h: h[:12] + "…" if h else "—")
df = df[["namespace", "doc_name", "chunks", "first_ingested", "last_updated", "file_hash"]]
df.columns = ["Namespace", "Document", "Chunks", "First Ingested", "Last Updated", "File Hash"]

st.dataframe(df, use_container_width=True, hide_index=True)
st.divider()

# ── Per-document actions ──────────────────────────────────────────────────────
st.subheader("Inspect / Delete a Document")

doc_entries  = [(d["doc_name"], d.get("namespace", "default")) for d in docs]
doc_names    = [d["doc_name"] for d in docs]
selected_doc = st.selectbox(
    "Select document",
    options=doc_names,
    format_func=lambda n: next(
        (f"{ns} / {n}" for dn, ns in doc_entries if dn == n), n
    ),
)
selected_doc_ns = next((ns for dn, ns in doc_entries if dn == selected_doc), "default")
if st.session_state.get("db_selected_doc") != selected_doc:
    st.session_state["db_selected_doc"]   = selected_doc
    st.session_state["db_chunks_loaded"]  = False

tab_view, tab_delete = st.tabs(["🔍 View Chunks", "🗑️ Delete Document"])

# ── View chunks tab ───────────────────────────────────────────────────────────
with tab_view:
    page_size        = st.selectbox("Chunks per page", options=[20, 50, 100, 200], index=1)
    page_num         = st.number_input("Page", min_value=1, value=1, step=1)
    include_full_text = st.checkbox("Include full chunk text", value=False)
    if st.button("Load chunk page", key="load_chunk_page"):
        st.session_state["db_chunks_loaded"] = True
    if st.session_state.get("db_chunks_loaded", False):
        offset = (int(page_num) - 1) * int(page_size)
        try:
            payload = requests.get(
                f"{API_BASE}/api/documents/{selected_doc}/chunks",
                params={
                    "model":        selected_model,
                    "limit":        int(page_size),
                    "offset":       int(offset),
                    "include_text": str(include_full_text).lower(),
                },
                timeout=30,
            ).json()
        except Exception as e:
            st.error(f"Failed to load chunks: {e}")
            payload = {"items": [], "total": 0, "offset": 0, "limit": page_size}

        chunk_rows = payload.get("items", [])
        total      = int(payload.get("total", 0))
        shown_to   = min(total, int(offset) + len(chunk_rows))
        st.caption(f"Showing chunks {int(offset)+1}–{shown_to} of {total} for **{selected_doc}**")
        for c in chunk_rows:
            with st.expander(f"Chunk #{c['chunk_index']}"):
                if include_full_text:
                    st.write(c.get("chunk", ""))
                else:
                    st.write(c.get("preview", ""))
                st.json(c.get("metadata", {}))
    else:
        st.info("Chunk content is lazy-loaded. Click **Load chunk page** to fetch.")

# ── Delete tab ────────────────────────────────────────────────────────────────
with tab_delete:
    st.warning(
        f"This will permanently delete **all chunks** for `{selected_doc}` "
        f"(namespace: `{selected_doc_ns}`) from the **{selected_model}** table."
    )
    confirm = st.text_input("Type the document name to confirm deletion", key="del_confirm")

    if st.button("🗑️ Delete", type="primary"):
        if confirm.strip() == selected_doc:
            resp = requests.delete(
                f"{API_BASE}/api/documents/{selected_doc}",
                params={"model": selected_model, "namespace": selected_doc_ns},
                timeout=30,
            )
            if resp.status_code == 200:
                st.success(f"Deleted all chunks for `{selected_doc}` from **{selected_model}** table.")
                st.rerun()
            else:
                st.error(f"Delete failed: {resp.text}")
        else:
            st.error("Document name does not match. Deletion cancelled.")
