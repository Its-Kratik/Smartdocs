"""Q&A query API routes."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import StreamingResponse

from api.schemas.query_schema import CitationOut, QueryRequest, QueryResponse
from src.utils.exceptions import PipelineError
from src.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/query", tags=["query"])


@router.post("/", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    """Ask a natural language question over the ingested documents.

    Args:
        request: Query payload including the question and optional filters.

    Returns:
        Full RAG response with answer, citations, and metadata.
    """
    from api.main import app

    pipeline = app.state.pipeline

    where: dict | None = None
    if request.doc_ids:
        where = {"doc_id": {"$in": request.doc_ids}}

    try:
        response = pipeline.query(question=request.question, where=where)
    except PipelineError as exc:
        logger.error("Pipeline error", error=exc.message, details=exc.details)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while processing your question.",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error in query endpoint", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred.",
        ) from exc

    citations_out = [
        CitationOut(
            filename=c.filename,
            page_number=c.page_number,
            chunk_index=c.chunk_index,
            content_preview=c.content_preview,
        )
        for c in response.citations
    ]

    return QueryResponse(
        answer=response.answer,
        citations=citations_out,
        confidence_score=response.confidence_score,
        is_partial=response.is_partial,
        retrieved_chunks=response.retrieved_chunks,
        latency_ms=response.latency_ms,
        is_grounded=response.is_grounded,
        grounding_issues=response.grounding_issues,
    )


@router.post("/stream")
async def query_stream(request: QueryRequest) -> StreamingResponse:
    """Stream the LLM answer as Server-Sent Events.

    Args:
        request: Query payload.

    Returns:
        SSE stream of answer deltas.
    """
    from api.main import app

    llm = app.state.llm
    pipeline = app.state.pipeline

    where: dict | None = None
    if request.doc_ids:
        where = {"doc_id": {"$in": request.doc_ids}}

    # Run retrieval synchronously to build context
    try:
        raw_chunks = pipeline._retriever.retrieve(request.question, where=where)
        ranked = pipeline._reranker.rerank(raw_chunks, top_k=request.top_k)
        context, _ = pipeline._assemble_context(ranked)
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Retrieval failed.") from exc

    from src.generation.prompt_templates import RAG_SYSTEM_PROMPT

    system_prompt = RAG_SYSTEM_PROMPT.render(
        context=context, filename_placeholder="<filename>"
    )

    async def event_generator():
        try:
            for delta in llm.generate_stream(
                system_prompt=system_prompt,
                user_message=request.question,
            ):
                yield f"data: {delta}\n\n"
        except Exception as exc:
            yield f"data: [ERROR] {exc}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
