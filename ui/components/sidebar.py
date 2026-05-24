"""Streamlit sidebar component for document upload and settings."""

from __future__ import annotations

import streamlit as st

from ui.utils.api_client import APIClient


def render_sidebar(client: APIClient) -> dict:
    """Render the sidebar and return current settings.

    Args:
        client: API client instance.

    Returns:
        Dict with keys ``top_k``, ``confidence_threshold``.
    """
    st.sidebar.title("📂 Documents")

    # ── File upload ───────────────────────────────────────────────────────────
    uploaded_files = st.sidebar.file_uploader(
        "Upload documents",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        help="PDF, DOCX, or TXT — max 50 MB each",
    )

    if st.sidebar.button("📤 Upload", disabled=not uploaded_files):
        progress = st.sidebar.progress(0, text="Uploading…")
        total = len(uploaded_files)
        errors: list[str] = []

        for idx, f in enumerate(uploaded_files):
            try:
                result = client.upload_document(f.read(), f.name)
                st.sidebar.success(
                    f"✅ {f.name} — {result['chunks_created']} chunks"
                )
            except Exception as exc:
                errors.append(f"{f.name}: {exc}")
            progress.progress((idx + 1) / total)

        progress.empty()
        if errors:
            for err in errors:
                st.sidebar.warning(f"⚠️ {err}")
        st.rerun()

    # ── Document list ─────────────────────────────────────────────────────────
    st.sidebar.divider()
    st.sidebar.subheader("Uploaded documents")

    try:
        doc_list = client.list_documents()
        docs = doc_list.get("documents", [])
    except Exception:
        docs = []
        st.sidebar.warning("Could not load document list.")

    if not docs:
        st.sidebar.caption("No documents uploaded yet.")
    else:
        for doc in docs:
            col1, col2 = st.sidebar.columns([4, 1])
            col1.caption(f"📄 {doc['filename']}")
            if col2.button("🗑️", key=f"del_{doc['doc_id']}"):
                try:
                    client.delete_document(doc["doc_id"])
                    st.sidebar.success(f"Deleted {doc['filename']}")
                    st.rerun()
                except Exception as exc:
                    st.sidebar.warning(f"Delete failed: {exc}")

    # ── Settings ──────────────────────────────────────────────────────────────
    st.sidebar.divider()
    st.sidebar.subheader("⚙️ Settings")

    top_k = st.sidebar.slider(
        "Results to retrieve (top-k)",
        min_value=1,
        max_value=10,
        value=5,
        help="Higher values retrieve more context but may slow responses.",
    )

    confidence_threshold = st.sidebar.slider(
        "Confidence threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.05,
        help="Answers below this threshold are flagged as low-confidence.",
    )

    return {"top_k": top_k, "confidence_threshold": confidence_threshold}
