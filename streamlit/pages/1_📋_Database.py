import streamlit as st
import requests
import pandas as pd
from ui_utils import show_ingest_status

import os
API_BASE = os.getenv("API_BASE", "http://localhost:8001")

st.set_page_config(page_title="Database — Pacca Doc Store", layout="wide", page_icon="📋")
show_ingest_status()
st.title("📋 Database")
st.caption("Browse indexed documents, inspect chunks, and delete records.")

# ── Top stats bar ─────────────────────────────────────────────────────────────
try:
    r = requests.get(f"{API_BASE}/api/stats", timeout=30)
    r.raise_for_status()
    stats = r.json()
except Exception as e:
    st.error(f"Cannot reach API: {e}")
    st.stop()
if "documents" not in stats or "chunks" not in stats:
    st.error(f"Unexpected /api/stats payload (wrong API_BASE or server?): {stats!r}")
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
if st.session_state.get("db_selected_doc") != selected_doc:
    st.session_state["db_selected_doc"] = selected_doc
    st.session_state["db_chunks_loaded"] = False

tab_view, tab_delete = st.tabs(["🔍 View Chunks", "🗑️ Delete Document"])

# ── View chunks tab ───────────────────────────────────────────────────────────
with tab_view:
    page_size = st.selectbox("Chunks per page", options=[20, 50, 100, 200], index=1)
    page_num = st.number_input("Page", min_value=1, value=1, step=1)
    include_full_text = st.checkbox("Include full chunk text", value=False)
    if st.button("Load chunk page", key="load_chunk_page"):
        st.session_state["db_chunks_loaded"] = True
    if st.session_state.get("db_chunks_loaded", False):
        offset = (int(page_num) - 1) * int(page_size)
        try:
            payload = requests.get(
                f"{API_BASE}/api/documents/{selected_doc}/chunks",
                params={
                    "limit": int(page_size),
                    "offset": int(offset),
                    "include_text": str(include_full_text).lower(),
                },
                timeout=30,
            ).json()
        except Exception as e:
            st.error(f"Failed to load chunks: {e}")
            payload = {"items": [], "total": 0, "offset": 0, "limit": page_size}

        chunk_rows = payload.get("items", [])
        total = int(payload.get("total", 0))
        shown_to = min(total, int(offset) + len(chunk_rows))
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
