"""FinDocQA API — RAG over financial documents.

Endpoints:
  POST /api/documents   upload + index a PDF (multipart)
  GET  /api/documents   list indexed documents
  POST /api/ask         {"question": "..."} -> grounded answer with citations
  GET  /api/health      liveness + config info

Run:  uvicorn main:app --reload --port 8000
"""

from dotenv import load_dotenv

load_dotenv()  # must run before rag/storage read env vars

import anthropic
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import rag
import storage

MAX_PDF_BYTES = 50 * 1024 * 1024  # 50 MB

app = FastAPI(title="FinDocQA API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:4200"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "model": rag.CLAUDE_MODEL,
        "embeddings": rag.EMBEDDING_MODEL,
        "storage": storage.storage_backend(),
        "documents_indexed": len(rag.list_documents()),
    }


@app.get("/api/documents")
def documents() -> list[dict]:
    return rag.list_documents()


@app.post("/api/documents")
async def upload_document(file: UploadFile = File(...)) -> dict:
    if file.content_type not in ("application/pdf", "application/x-pdf"):
        raise HTTPException(status_code=415, detail="Only PDF files are supported")

    data = await file.read()
    if len(data) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="PDF larger than 50 MB")
    if not data:
        raise HTTPException(status_code=422, detail="Empty file")

    try:
        uri = storage.save_document(file.filename, data)
        return rag.ingest_pdf(file.filename, data, uri)
    except rag.MissingKeyError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.post("/api/ask")
def ask(req: AskRequest) -> dict:
    try:
        return rag.answer_question(req.question)
    except rag.MissingKeyError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except anthropic.RateLimitError:
        raise HTTPException(status_code=429, detail="Claude API rate limit hit — retry shortly")
    except anthropic.APIStatusError as e:
        raise HTTPException(status_code=502, detail=f"Claude API error ({e.status_code}): {e.message}")
    except anthropic.APIConnectionError:
        raise HTTPException(status_code=502, detail="Could not reach the Claude API — check your network")
