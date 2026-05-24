"""FastAPI application entry point for SmartDocs AI."""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.routes import documents, query
from config.settings import settings
from src.embeddings.bedrock_embeddings import BedrockEmbeddings
from src.generation.bedrock_llm import BedrockLLM
from src.pipeline.answer_validator import AnswerValidator
from src.pipeline.rag_pipeline import RAGPipeline
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import Reranker
from src.utils.exceptions import SmartDocsError
from src.utils.logger import configure_logging, get_logger
from src.vectorstore.chroma_store import ChromaStore

configure_logging(settings.LOG_LEVEL)
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Initialise and tear down heavy resources on startup/shutdown."""
    logger.info("SmartDocs AI starting up…")

    # ── Embedder: try Bedrock, fall back to local ──────────────────────────────
    try:
        embedder = BedrockEmbeddings(
            model_id=settings.EMBEDDING_MODEL_ID,
            region_name=settings.AWS_REGION,
            api_key=settings.BEDROCK_API_KEY,
            secret_key=settings.AWS_SECRET_ACCESS_KEY,
        )
        # Probe with a short string to validate credentials early
        embedder.embed_query("ping")
        logger.info("Bedrock embeddings active")
    except Exception as exc:
        logger.warning(
            "Bedrock embedder unavailable — switching to local embeddings",
            error=str(exc),
        )
        from src.embeddings.local_embeddings import LocalEmbeddings
        embedder = LocalEmbeddings()

    app.state.embedder = embedder

    app.state.vector_store = ChromaStore(
        persist_directory=settings.CHROMA_PERSIST_DIR
    )

    # ── LLM: try Bedrock, fall back to local ──────────────────────────────────
    try:
        llm = BedrockLLM(
            model_id=settings.LLM_MODEL_ID,
            fallback_model_id=settings.FALLBACK_MODEL_ID,
            region_name=settings.AWS_REGION,
            api_key=settings.BEDROCK_API_KEY,
            secret_key=settings.AWS_SECRET_ACCESS_KEY,
            temperature=settings.LLM_TEMPERATURE,
            max_tokens=settings.MAX_TOKENS,
        )
        # Probe with a minimal call to validate credentials
        llm.generate(system_prompt="", user_message="ping")
        logger.info("Bedrock LLM active")
    except Exception as exc:
        logger.warning(
            "Bedrock LLM unavailable — switching to local LLM",
            error=str(exc),
        )
        from src.generation.local_llm import LocalLLM
        llm = LocalLLM()

    app.state.llm = llm

    app.state.retriever = HybridRetriever(
        vector_store=app.state.vector_store,
        embedder=app.state.embedder,
        top_k=settings.TOP_K_RESULTS,
    )

    app.state.reranker = Reranker()

    validator = AnswerValidator(llm=app.state.llm)

    app.state.pipeline = RAGPipeline(
        retriever=app.state.retriever,
        reranker=app.state.reranker,
        llm=app.state.llm,
        validator=validator,
        top_k=settings.TOP_K_RESULTS,
    )

    logger.info("SmartDocs AI ready.")
    yield

    logger.info("SmartDocs AI shutting down.")



app = FastAPI(
    title="SmartDocs AI",
    description="Multi-document Q&A — upload PDFs, DOCX, and TXT files and ask questions.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# ── CORS ──────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request logging middleware ────────────────────────────────────────────────
@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log each incoming request and its response time."""
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    logger.info(
        "HTTP request",
        method=request.method,
        path=request.url.path,
        status=response.status_code,
        latency_ms=round(elapsed_ms, 2),
    )
    return response


# ── Global exception handler ──────────────────────────────────────────────────
@app.exception_handler(SmartDocsError)
async def smartdocs_error_handler(request: Request, exc: SmartDocsError):
    """Convert SmartDocsError subclasses into structured JSON responses."""
    logger.error("Application error", error=exc.message, details=exc.details)
    return JSONResponse(
        status_code=500,
        content={"error": exc.message},
    )


@app.exception_handler(Exception)
async def generic_error_handler(request: Request, exc: Exception):
    """Catch-all handler — never expose stack traces to clients."""
    logger.exception("Unhandled exception", error=str(exc))
    return JSONResponse(
        status_code=500,
        content={"error": "An internal error occurred."},
    )


# ── Health check ──────────────────────────────────────────────────────────────
@app.get("/health", tags=["health"])
async def health_check() -> dict:
    """Returns 200 when the service is running."""
    return {"status": "ok", "service": "smartdocs-ai"}


# ── Routers ───────────────────────────────────────────────────────────────────
app.include_router(documents.router, prefix="/api/v1")
app.include_router(query.router, prefix="/api/v1")
