"""Chat interface component."""

from __future__ import annotations

import streamlit as st

from ui.components.citation_viewer import render_citations


def render_chat(
    history: list[dict],
    confidence_threshold: float,
) -> None:
    """Render the full conversation history.

    Args:
        history: List of exchange dicts with keys
            ``question``, ``answer``, ``citations``,
            ``confidence_score``, ``is_partial``, ``latency_ms``.
        confidence_threshold: Below this confidence, show a warning badge.
    """
    for exchange in history:
        with st.chat_message("user"):
            st.write(exchange["question"])

        with st.chat_message("assistant"):
            if exchange.get("is_partial"):
                st.warning("⚠️ **Partial Answer** — the documents may not fully cover this question.")

            st.write(exchange["answer"])

            confidence = exchange.get("confidence_score", 0.0)
            _render_confidence_badge(confidence, confidence_threshold)

            render_citations(exchange.get("citations", []))

            st.caption(f"⏱ {exchange.get('latency_ms', 0):.0f} ms")


def _render_confidence_badge(score: float, threshold: float) -> None:
    """Render a colour-coded confidence badge.

    Args:
        score: Confidence score (0–1).
        threshold: Below this value, badge is rendered in red.
    """
    pct = int(score * 100)
    if score >= threshold:
        colour = "green" if score >= 0.7 else "orange"
        label = "High" if score >= 0.7 else "Medium"
    else:
        colour = "red"
        label = "Low"

    st.markdown(
        f'<span style="background:{colour};color:white;padding:2px 8px;'
        f'border-radius:4px;font-size:0.8em">🎯 Confidence: {label} ({pct}%)</span>',
        unsafe_allow_html=True,
    )
