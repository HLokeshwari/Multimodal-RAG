import streamlit as st
import requests
from ui_utils import show_ingest_status

import os
API_BASE = os.getenv("API_BASE", "http://localhost:8001/rag")

MODELS = {
    "azure": "☁️ Azure text-embedding-3-large (3072 dims)",
    "jina":  "🤖 JinaAI jina-embeddings-v3 (1024 dims)",
    "clip":  "🖼️ CLIP clip-vit-base-patch32 (512 dims) — Multimodal",
}

st.set_page_config(page_title="Search — Pacca Doc Store", layout="wide", page_icon="🔍")
show_ingest_status()

st.title("🔍 Search & Ask")
st.caption(
    "Hybrid RRF retrieval (vector + full-text) with AI-generated answers via Azure OpenAI. "
    "Select **CLIP** model to search documents that contain images."
)
st.divider()

# ── Sidebar filters ───────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Search Settings")

    # Model selector
    embed_model = st.radio(
        "Embedding model",
        options=list(MODELS.keys()),
        format_func=lambda m: MODELS[m],
        key="search_embed_model",
        help="Must match the model used when the documents were ingested.",
    )

    st.markdown("---")
    top_k = st.slider("Top-K context chunks", min_value=1, max_value=20, value=5)

    st.markdown("---")
    st.header("🏷️ Namespace")
    try:
        all_namespaces = requests.get(
            f"{API_BASE}/api/namespaces",
            params={"model": embed_model},
            timeout=30,
        ).json()
    except Exception:
        all_namespaces = []

    if all_namespaces:
        selected_namespace = st.selectbox(
            "Filter by namespace (blank = all)",
            options=[""] + all_namespaces,
            format_func=lambda v: "All namespaces" if v == "" else v,
            key="search_namespace",
        ) or None
    else:
        selected_namespace = None
        st.info("No namespaces found yet.")

    st.markdown("---")
    st.header("📂 Filter by Document")
    try:
        doc_params = {"model": embed_model}
        if selected_namespace:
            doc_params["namespace"] = selected_namespace
        all_docs = requests.get(
            f"{API_BASE}/api/documents/names",
            params=doc_params,
            timeout=30,
        ).json()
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
        st.info(f"No documents indexed for **{embed_model}** model yet.")

# ── Query input ───────────────────────────────────────────────────────────────
st.subheader("Ask a Question")

# Show active model badge
model_label = MODELS.get(embed_model, embed_model)
st.caption(f"Searching with: **{model_label}**")

query = st.text_area(
    "Your question",
    height=120,
    placeholder="e.g. What is this document about?",
    label_visibility="collapsed",
)

run = st.button("🔎 Search & Answer", type="primary", use_container_width=True)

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
        if embed_model == "clip":
            payload = {"query": query, "top_k": top_k}
            if selected_namespace:
                payload["namespace"] = selected_namespace
            if selected_docs:
                payload["filter_docs"] = selected_docs
            endpoint = f"{API_BASE}/api/search/multimodal"
        else:
            payload = {"query": query, "top_k": top_k, "model": embed_model}
            if selected_namespace:
                payload["namespace"] = selected_namespace
            if selected_docs:
                payload["filter_docs"] = selected_docs
            endpoint = f"{API_BASE}/api/search"

        try:
            resp = requests.post(endpoint, json=payload, timeout=120)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            st.error(f"Search failed: {e}")
            st.stop()

    ans  = data.get("answer", "")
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
        ns_label  = h.get("namespace", "default")
        chunk_type = h.get("type") or (h.get("metadata") or {}).get("type", "text")
        type_icon  = "🖼️" if chunk_type == "image" else "📝"
        with st.expander(
            f"#{i} {type_icon} · `{ns_label}` · **{h['doc_name']}** · chunk {h['chunk_index']} · score `{h['score']:.5f}`"
        ):
            st.progress(score_pct / 100, text=f"Relevance score: {h['score']:.5f}")
            if chunk_type == "image":
                meta = h.get("metadata") or {}
                img_b64 = meta.get("image_base64", "")
                if img_b64:
                    import base64
                    st.image(
                        base64.b64decode(img_b64),
                        caption=f"Page {meta.get('page_number', '?')} — {h['doc_name']}",
                        use_container_width=True,
                    )
                else:
                    st.write(h["chunk"])
            else:
                st.write(h["chunk"])
            with st.container():
                st.caption("Metadata")
                st.json(h["metadata"], expanded=False)
