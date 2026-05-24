# 🧠 SmartDocs AI

> Multi-document Q&A powered by **AWS Bedrock** · Claude 3.5 Sonnet · Titan Embeddings V2

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![FastAPI](https://img.shields.io/badge/FastAPI-0.108-009688)
![Streamlit](https://img.shields.io/badge/Streamlit-1.29-FF4B4B)

SmartDocs AI lets you upload PDF, DOCX, and TXT documents and ask natural language questions, receiving **cited, accurate answers** backed by a production-grade RAG pipeline.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Streamlit UI                             │
│  Upload │ Chat Q&A │ Citations │ Confidence │ History           │
└───────────────────────┬─────────────────────────────────────────┘
                        │ HTTP
┌───────────────────────▼─────────────────────────────────────────┐
│                   FastAPI  /api/v1                               │
│  POST /documents/upload   GET /documents/   DELETE /documents/  │
│  POST /query              POST /query/stream                    │
└──────┬────────────────────────────────┬───────────────────────┘
       │                                │
┌──────▼──────────┐          ┌──────────▼──────────────────────┐
│  Ingestion      │          │         RAG Pipeline             │
│  ─ PDF/DOCX/TXT │          │  1. Query reformulation          │
│  ─ Preprocessor │          │  2. Hybrid retrieval (BM25+vec)  │
│  ─ Chunker      │          │  3. RRF fusion + reranking       │
└──────┬──────────┘          │  4. Context assembly             │
       │                     │  5. LLM generation               │
┌──────▼──────────┐          │  6. Confidence scoring           │
│  Titan V2       │          │  7. Hallucination check          │
│  Embeddings     │          └──────────┬───────────────────────┘
└──────┬──────────┘                     │
       │                     ┌──────────▼──────────────────────┐
┌──────▼──────────┐          │  Claude 3.5 Sonnet (Bedrock)     │
│  ChromaDB       │◄─────────│  Streaming + standard modes      │
│  (persistent)   │          └─────────────────────────────────┘
└─────────────────┘
```

---

## Prerequisites

- Python 3.10+
- AWS account with Bedrock access enabled
- Bedrock model access for:
  - `anthropic.claude-3-5-sonnet-20241022-v2:0`
  - `amazon.titan-embed-text-v2:0`

---

## Setup

### 1. Clone

```bash
git clone https://github.com/your-org/smartdocs-ai.git
cd smartdocs-ai
```

### 2. Create virtual environment

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
# or
make install
```

### 4. Configure environment

```bash
cp .env.example .env
```

Edit `.env` and fill in your values:

| Variable | Description | Default |
|---|---|---|
| `BEDROCK_API_KEY` | AWS Bedrock API key | **required** |
| `AWS_REGION` | AWS region | `us-east-1` |
| `CHROMA_PERSIST_DIR` | ChromaDB storage path | `./chroma_db` |
| `CHUNK_SIZE` | Characters per chunk | `512` |
| `CHUNK_OVERLAP` | Overlap between chunks | `50` |
| `TOP_K_RESULTS` | Chunks to retrieve | `5` |
| `LLM_TEMPERATURE` | Generation temperature | `0.2` |
| `MAX_TOKENS` | Max response tokens | `1024` |
| `LOG_LEVEL` | Logging level | `INFO` |
| `API_HOST` | FastAPI bind host | `0.0.0.0` |
| `API_PORT` | FastAPI bind port | `8000` |

---

## Running

### Start the API

```bash
uvicorn api.main:app --reload
# or
make run-api
```

API docs available at: http://localhost:8000/docs

### Start the UI

In a **separate terminal**:

```bash
streamlit run ui/app.py
# or
make run-ui
```

UI available at: http://localhost:8501

---

## Running Tests

```bash
# All tests with coverage
make test

# Unit tests only
make test-unit

# Integration tests only
make test-integration
```

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Service health check |
| `POST` | `/api/v1/documents/upload` | Upload PDF, DOCX, or TXT |
| `GET` | `/api/v1/documents/` | List all uploaded documents |
| `DELETE` | `/api/v1/documents/{doc_id}` | Delete a document |
| `POST` | `/api/v1/query/` | Ask a question (full response) |
| `POST` | `/api/v1/query/stream` | Ask a question (SSE stream) |

### Example query

```bash
curl -X POST http://localhost:8000/api/v1/query/ \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the refund policy?", "top_k": 5}'
```

---

## Demo Script

1. Open the Streamlit UI at http://localhost:8501
2. Upload a PDF via the sidebar
3. Upload a DOCX
4. Ask: *"What is the main topic of these documents?"*
5. View: cited answer + confidence badge + source citations
6. Ask a follow-up question
7. Ask a vague question to trigger the **Partial Answer** warning
8. Visit http://localhost:8000/docs to explore the OpenAPI spec

---

## Architecture Decisions

| Component | Choice | Reason |
|---|---|---|
| **LLM** | Claude 3.5 Sonnet via Bedrock | 200k context window, strong instruction following, citation discipline |
| **Embeddings** | Titan Text V2 | 1024-dim, native Bedrock, no external API dependency |
| **Vector store** | ChromaDB | Persistent, local, zero infrastructure overhead for hackathon scale |
| **Keyword search** | BM25 (rank-bm25) | Catches exact-match queries semantic search misses |
| **Fusion** | Reciprocal Rank Fusion | Parameter-free, robust across score distributions |
| **Chunking** | Recursive character splitter | Handles diverse document formats without sentence-boundary errors |
| **API** | FastAPI | Async-native, auto OpenAPI docs, excellent Pydantic integration |
| **UI** | Streamlit | Rapid prototyping, built-in file upload, minimal frontend code |

---

## Known Limitations

- BM25 index is in-memory and rebuilt on every document upload (not persistent across restarts)
- ChromaDB `delete_document` uses a metadata filter; very large collections may be slow
- Streaming endpoint (`/query/stream`) is synchronous under the hood — true async streaming requires additional refactoring
- The `ConfidenceScorer` and `HallucinationChecker` each make additional LLM calls, adding ~1–2 s to total latency
- File size limit is 50 MB; multi-hundred-page PDFs will produce many chunks and slow ingestion

---

## License

MIT
