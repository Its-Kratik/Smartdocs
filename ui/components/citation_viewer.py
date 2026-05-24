"""Citation viewer component for displaying source references."""

from __future__ import annotations

import streamlit as st


def render_citations(citations: list[dict]) -> None:
    """Render an expandable citations panel.

    Args:
        citations: List of citation dicts from the API response.
    """
    if not citations:
        st.caption("No citations available.")
        return

    with st.expander(f"📚 Sources ({len(citations)})", expanded=False):
        for idx, cite in enumerate(citations, start=1):
            st.markdown(
                f"**[{idx}]** `{cite['filename']}` — "
                f"Page {cite['page_number']}, Chunk {cite['chunk_index']}"
            )
            st.caption(f"> {cite['content_preview'][:200]}…")
            st.divider()
