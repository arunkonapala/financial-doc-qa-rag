"""RAG pipeline: ingest financial PDFs into FAISS, answer questions with Claude.

Ingestion:  pypdf text extraction (per page) -> LangChain recursive chunking
            -> Cohere embeddings (embed-english-v3.0) -> FAISS index on disk
Answering:  embed question -> FAISS top-k retrieval -> Claude Opus 4.8 with a
            schema-enforced answer (grounded, with per-source citations)
"""

import io
import json
import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import anthropic
from pydantic import BaseModel, Field
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from langchain_cohere import CohereEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger("finqa.rag")

BASE_DIR = Path(__file__).parent
INDEX_DIR = BASE_DIR / "faiss_index"
REGISTRY_PATH = BASE_DIR / "documents.json"

EMBEDDING_MODEL = "embed-english-v3.0"
CLAUDE_MODEL = "claude-opus-4-8"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K = 6

_lock = threading.Lock()
_vectorstore: Optional[FAISS] = None
_embeddings: Optional[CohereEmbeddings] = None
_claude: Optional[anthropic.Anthropic] = None


# ---------- structured answer schema (enforced by Claude) ----------

class SourceCitation(BaseModel):
    document: str = Field(description="Filename of the source document")
    page: int = Field(description="Page number the evidence comes from (1-indexed)")
    quote: str = Field(description="Short verbatim excerpt (max ~40 words) supporting the answer")


class GroundedAnswer(BaseModel):
    answer: str = Field(description="Direct answer to the question, grounded ONLY in the provided context")
    sources: List[SourceCitation] = Field(description="Citations for every claim in the answer (empty if not answerable)")
    answerable: bool = Field(description="False if the context does not contain the information needed")


# ---------- lazy clients ----------

def _require_key(name: str, url: str) -> str:
    value = os.getenv(name)
    if not value:
        raise MissingKeyError(f"{name} is not set. Get a key at {url} and add it to backend/.env")
    return value


class MissingKeyError(RuntimeError):
    pass


def get_embeddings() -> CohereEmbeddings:
    global _embeddings
    if _embeddings is None:
        _require_key("COHERE_API_KEY", "https://dashboard.cohere.com/api-keys")
        _embeddings = CohereEmbeddings(model=EMBEDDING_MODEL)
    return _embeddings


def get_claude() -> anthropic.Anthropic:
    global _claude
    if _claude is None:
        _require_key("ANTHROPIC_API_KEY", "https://platform.claude.com/")
        _claude = anthropic.Anthropic()
    return _claude


def _load_vectorstore() -> Optional[FAISS]:
    global _vectorstore
    if _vectorstore is None and (INDEX_DIR / "index.faiss").exists():
        _vectorstore = FAISS.load_local(
            str(INDEX_DIR), get_embeddings(), allow_dangerous_deserialization=True
        )
    return _vectorstore


# ---------- document registry ----------

def list_documents() -> list[dict]:
    if REGISTRY_PATH.exists():
        return json.loads(REGISTRY_PATH.read_text())
    return []


def _register_document(entry: dict) -> None:
    docs = [d for d in list_documents() if d["filename"] != entry["filename"]]
    docs.append(entry)
    REGISTRY_PATH.write_text(json.dumps(docs, indent=2))


# ---------- ingestion ----------

def ingest_pdf(filename: str, data: bytes, storage_uri: str) -> dict:
    """Extract, chunk, embed, and index one PDF. Returns registry entry."""
    try:
        reader = PdfReader(io.BytesIO(data))
    except PyPdfError as e:
        raise ValueError(f"Invalid or corrupted PDF ({filename}): {e}")
    page_docs: list[Document] = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            page_docs.append(
                Document(page_content=text, metadata={"source": filename, "page": page_num})
            )
    if not page_docs:
        raise ValueError(f"No extractable text found in {filename} — is it a scanned/image PDF?")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(page_docs)

    global _vectorstore
    with _lock:
        store = _load_vectorstore()
        if store is None:
            _vectorstore = FAISS.from_documents(chunks, get_embeddings())
        else:
            store.add_documents(chunks)
        _vectorstore.save_local(str(INDEX_DIR))

    entry = {
        "filename": filename,
        "pages": len(reader.pages),
        "chunks": len(chunks),
        "storage_uri": storage_uri,
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
    }
    _register_document(entry)
    logger.info("Indexed %s: %d pages -> %d chunks", filename, entry["pages"], entry["chunks"])
    return entry


# ---------- retrieval + answer ----------

SYSTEM_PROMPT = (
    "You are a financial research assistant answering questions about a company's "
    "annual reports, SEC filings, investment policies, and compliance documents. "
    "Answer ONLY from the provided context excerpts. If the context does not contain "
    "the information, set answerable=false and say so in the answer — never guess or "
    "use outside knowledge for facts and figures. Cite every claim with the document "
    "and page it came from. Be precise with numbers, dates, and financial terms."
)


def answer_question(question: str) -> dict:
    store = _load_vectorstore()
    if store is None:
        raise ValueError("No documents indexed yet — upload at least one PDF first.")

    results = store.similarity_search(question, k=TOP_K)

    context_blocks = []
    for i, doc in enumerate(results, start=1):
        src = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", 0)
        context_blocks.append(
            f"[Excerpt {i} | document: {src} | page: {page}]\n{doc.page_content}"
        )
    context = "\n\n".join(context_blocks)

    response = get_claude().messages.parse(
        model=CLAUDE_MODEL,
        max_tokens=4096,
        thinking={"type": "adaptive"},
        system=SYSTEM_PROMPT,
        messages=[{
            "role": "user",
            "content": (
                f"Context excerpts from the indexed documents:\n\n{context}\n\n"
                f"Question: {question}"
            ),
        }],
        output_format=GroundedAnswer,
    )
    grounded: GroundedAnswer = response.parsed_output

    return {
        "question": question,
        "answer": grounded.answer,
        "answerable": grounded.answerable,
        "sources": [s.model_dump() for s in grounded.sources],
        "retrieved_chunks": [
            {
                "document": d.metadata.get("source", "unknown"),
                "page": d.metadata.get("page", 0),
                "preview": d.page_content[:200],
            }
            for d in results
        ],
    }
