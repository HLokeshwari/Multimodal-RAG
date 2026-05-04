import streamlit as st
import requests
import pandas as pd
from ui_utils import show_ingest_status

import os
API_BASE = os.getenv("API_BASE", "http://localhost:8000")

st.set_page_config(page_title="Database — Pacca Doc Store", layout="wide", page_icon="📋")
show_ingest_status()
st.title("📋 Database")
st.caption("Browse indexed documents, inspect chunks, and delete records.")

# ── Top stats bar ─────────────────────────────────────────────────────────────
try:
    stats = requests.get(f"{API_BASE}/api/stats", timeout=30).json()
except Exception as e:
    st.error(f"Cannot reach API: {e}")
    st.stop()

c1, c2 = st.columns(2)
c1.metric("📄 Documents", stats["documents"])
c2.metric("🧩 Total chunks", stats["chunks"])
st.divider()

# ── Document table ────────────────────────────────────────────────────────────
st.subheader("Indexed Documents")

try:
    docs = requests.get(f"{API_BASE}/api/documents", timeout=30).json()
except Exception as e:
    st.error(f"Failed to load documents: {e}")
    st.stop()

if not docs:
    st.info("No documents ingested yet. Go to the Upload page to add files.")
    st.stop()

df = pd.DataFrame(docs)
df["file_hash"] = df["file_hash"].apply(lambda h: h[:12] + "…" if h else "—")
df.columns = ["Document", "Chunks", "First Ingested", "Last Updated", "File Hash"]

st.dataframe(df, width="stretch", hide_index=True)
st.divider()

# ── Per-document actions ──────────────────────────────────────────────────────
st.subheader("Inspect / Delete a Document")

doc_names = [d["doc_name"] for d in docs]
selected_doc = st.selectbox("Select document", doc_names)

tab_view, tab_delete = st.tabs(["🔍 View Chunks", "🗑️ Delete Document"])

# ── View chunks tab ───────────────────────────────────────────────────────────
with tab_view:
    try:
        chunk_rows = requests.get(
            f"{API_BASE}/api/documents/{selected_doc}/chunks", timeout=30
        ).json()
    except Exception as e:
        st.error(f"Failed to load chunks: {e}")
        chunk_rows = []

    st.caption(f"{len(chunk_rows)} chunks for **{selected_doc}**")
    for c in chunk_rows:
        with st.expander(f"Chunk #{c['chunk_index']}"):
            st.write(c["chunk"])
            st.json(c["metadata"])

# ── Delete tab ────────────────────────────────────────────────────────────────
with tab_delete:
    st.warning(f"This will permanently delete **all chunks** for `{selected_doc}` from the database.")
    confirm = st.text_input("Type the document name to confirm deletion", key="del_confirm")

    if st.button("🗑️ Delete", type="primary"):
        if confirm.strip() == selected_doc:
            resp = requests.delete(f"{API_BASE}/api/documents/{selected_doc}", timeout=30)
            if resp.status_code == 200:
                st.success(f"Deleted all chunks for `{selected_doc}`.")
                st.rerun()
            else:
                st.error(f"Delete failed: {resp.text}")
        else:
            st.error("Document name does not match. Deletion cancelled.")
