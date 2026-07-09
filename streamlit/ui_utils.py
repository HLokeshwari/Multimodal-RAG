"""Shared UI helpers used across all Streamlit pages."""
import streamlit as st

import os
API_BASE = os.getenv("API_BASE", "http://localhost:8001/rag")


def show_ingest_status():
    """
    Renders a live ingest-status widget in the sidebar.
    Call this from every page. Polls the API for job status.
    """
    import time
    import requests

    job_id = st.session_state.get("ingest_job_id")
    if not job_id:
        return

    try:
        job = requests.get(f"{API_BASE}/api/upload/status/{job_id}", timeout=30).json()
    except Exception:
        return

    status = job.get("status")
    total = job.get("total", 1)
    completed = job.get("completed", 0)
    current = job.get("current_file", "")

    with st.sidebar:
        st.divider()
        if status in ("starting", "running"):
            pct = completed / total if total else 0
            st.markdown("#### ⏳ Ingesting…")
            st.progress(pct, text=f"{completed}/{total} — {current}")
            time.sleep(2)
            st.rerun()

        elif status == "done":
            results = job.get("results", [])
            ok = sum(1 for r in results if isinstance(r.get("result"), int) and r["result"] > 0)
            st.markdown(f"#### ✅ Ingest complete ({ok}/{len(results)} files)")
            if st.button("Dismiss", key="dismiss_ingest"):
                st.session_state.ingest_job_id = None
                st.rerun()
