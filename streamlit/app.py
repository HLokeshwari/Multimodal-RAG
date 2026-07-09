import streamlit as st
import requests
from ui_utils import show_ingest_status

import os
API_BASE = os.getenv("API_BASE", "http://localhost:8001/rag")

st.set_page_config(page_title="Pacca Doc Store", layout="wide", page_icon="🗄️")
show_ingest_status()

st.title("🗄️ Pacca Doc Store")
st.divider()

# ── Quick stats ──────────────────────────────────────────────────────────────
try:
    resp = requests.get(f"{API_BASE}/api/stats", timeout=30)
    resp.raise_for_status()
    stats = resp.json()

    c1, c2 = st.columns(2)
    c1.metric("📄 Documents indexed", stats["documents"])
    c2.metric("🧩 Total chunks", stats["chunks"])
except Exception as e:
    st.warning(f"Could not reach API: {e}")

st.divider()
st.markdown("""
### Navigation
Use the sidebar to switch between pages:

| Page | Purpose |
|------|---------|
| **📋 Database** | View, browse, and delete indexed documents |
| **📤 Upload** | Ingest new PDF / DOCX / TXT / MD files |
| **🔍 Search** | Query your documents and get AI-generated answers |
""")
