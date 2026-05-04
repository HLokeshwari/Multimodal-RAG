import streamlit as st
import requests
from ui_utils import show_ingest_status

import os
API_BASE = os.getenv("API_BASE", "http://localhost:8000")

st.set_page_config(page_title="Search — Pacca Doc Store", layout="wide", page_icon="🔍")
show_ingest_status()

st.title("🔍 Search & Ask")
st.caption("Hybrid RRF retrieval (vector + full-text) with AI-generated answers via Azure OpenAI.")
st.divider()

# ── Sidebar filters ───────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Search Settings")
    top_k = st.slider("Top-K context chunks", min_value=1, max_value=20, value=5)

    st.markdown("---")
    st.header("📂 Filter by Document")
    try:
        all_docs = requests.get(f"{API_BASE}/api/documents/names", timeout=30).json()
    except Exception:
        all_docs = []

    if all_docs:
        selected_docs = st.multiselect(
            "Limit search to these docs (blank = all)",
            options=all_docs,
            default=[],
        )
    else:
        selected_docs = []
        st.info("No documents indexed yet.")

# ── Query input ───────────────────────────────────────────────────────────────
st.subheader("Ask a Question")
query = st.text_area(
    "Your question",
    height=120,
    placeholder="e.g. What is this document about?",
    label_visibility="collapsed",
)

run = st.button("🔎 Search & Answer", type="primary", width="stretch")

# small muted clear link below the button
if st.button("✕ Clear", key="clear_btn"):
    st.rerun()
st.divider()

# ── Run retrieval + LLM ───────────────────────────────────────────────────────
if run:
    if not query.strip():
        st.warning("Please enter a question.")
        st.stop()

    with st.spinner("Searching & generating answer…"):
        payload = {"query": query, "top_k": top_k}
        if selected_docs:
            payload["filter_docs"] = selected_docs

        try:
            resp = requests.post(f"{API_BASE}/api/search", json=payload, timeout=120)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            st.error(f"Search failed: {e}")
            st.stop()

    ans = data.get("answer", "")
    hits = data.get("chunks", [])

    if not hits:
        st.error("No relevant chunks found. Try a different query or upload more documents.")
        st.stop()

    # ── Answer ────────────────────────────────────────────────────────────────
    st.subheader("💡 Answer")
    st.markdown(ans)
    st.divider()

    # ── Retrieved chunks ──────────────────────────────────────────────────────
    st.subheader(f"📚 Retrieved Chunks ({len(hits)})")

    for i, h in enumerate(hits, 1):
        score_pct = min(h["score"] * 1000, 100)
        with st.expander(
            f"#{i} · **{h['doc_name']}** · chunk {h['chunk_index']} · score `{h['score']:.5f}`"
        ):
            st.progress(score_pct / 100, text=f"Relevance score: {h['score']:.5f}")
            st.write(h["chunk"])
            with st.container():
                st.caption("Metadata")
                st.json(h["metadata"], expanded=False)
