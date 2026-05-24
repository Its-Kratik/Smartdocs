"""SmartDocs AI — Streamlit frontend application."""

from __future__ import annotations

import streamlit as st

from ui.components.chat import render_chat
from ui.components.sidebar import render_sidebar
from ui.utils.api_client import APIClient

st.set_page_config(
    page_title="SmartDocs AI — Powered by AWS Bedrock",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Session state initialisation ──────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history: list[dict] = []

if "client" not in st.session_state:
    st.session_state.client = APIClient()

client: APIClient = st.session_state.client

# ── Header ─────────────────────────────────────────────────────────────────────
st.title("🧠 SmartDocs AI")
st.caption("Powered by AWS Bedrock · Claude 3.5 Sonnet · Titan Embeddings V2")

# ── Backend health check ───────────────────────────────────────────────────────
if not client.health_check():
    st.error(
        "⛔ Backend is not reachable. "
        "Run `uvicorn api.main:app --reload` and refresh this page."
    )
    st.stop()

# ── Sidebar ────────────────────────────────────────────────────────────────────
settings = render_sidebar(client)

# ── Chat history ───────────────────────────────────────────────────────────────
MAX_HISTORY: int = 10
render_chat(
    st.session_state.history[-MAX_HISTORY:],
    confidence_threshold=settings["confidence_threshold"],
)

# ── Query input ────────────────────────────────────────────────────────────────
question = st.chat_input("Ask a question about your documents…")

if question:
    with st.spinner("Thinking…"):
        try:
            result = client.query(question=question, top_k=settings["top_k"])
        except Exception as exc:
            st.warning(f"⚠️ Query failed: {exc}")
            result = None

    if result:
        exchange = {
            "question": question,
            "answer": result.get("answer", ""),
            "citations": result.get("citations", []),
            "confidence_score": result.get("confidence_score", 0.0),
            "is_partial": result.get("is_partial", False),
            "latency_ms": result.get("latency_ms", 0.0),
        }
        st.session_state.history.append(exchange)
        # Cap history length
        st.session_state.history = st.session_state.history[-MAX_HISTORY:]
        st.rerun()
