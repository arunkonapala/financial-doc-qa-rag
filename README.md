# 📊 FinDocQA — Financial Document Q&A with RAG

**Business problem:** analysts and compliance teams spend hours manually searching annual reports, SEC filings, investment policies, and compliance documents to answer routine questions. FinDocQA turns that document pile into a question-answering system: upload the PDFs once, then ask in plain English and get **grounded answers with document + page citations** in seconds.

## 🧠 Architecture

```
                        ┌──────────── INGESTION ────────────┐
 📄 PDF upload ──▶ FastAPI ──▶ AWS S3 archive (optional; local fallback)
                        │
                        ▼
        LangChain: pypdf page extraction → RecursiveCharacterTextSplitter
                        │            (1000-char chunks, 150 overlap)
                        ▼
        Cohere embeddings (embed-english-v3.0) ──▶ FAISS index (persisted to disk)

                        ┌──────────── RETRIEVAL ────────────┐
 ❓ question ──▶ embed ──▶ FAISS top-6 similarity search ──▶ context excerpts
                        │
                        ▼
        Claude Opus 4.8 (adaptive thinking + structured output)
                        │
                        ▼
 ✅ { answer, answerable, sources[{document, page, quote}] } ──▶ Angular UI
```

| Layer | Technology | Role |
|---|---|---|
| Generation | **Claude Opus 4.8** (Anthropic SDK, `messages.parse`) | Grounded answers, schema-enforced citations, refuses when context is insufficient |
| Embeddings | **Cohere** `embed-english-v3.0` (via `langchain-cohere`) | Semantic vectors for chunks & queries |
| Vector store | **FAISS** (`faiss-cpu`, LangChain integration) | Fast local similarity search, persisted to disk |
| Orchestration | **LangChain** | PDF loading, chunking, vector-store plumbing |
| Storage | **AWS S3** (boto3, optional) | Raw document archive; transparent local fallback |
| API | **FastAPI** | Upload/index/ask endpoints, typed error mapping |
| Frontend | **Angular 20** | Document library + Q&A chat with citation cards |

### Design decisions worth noting

- **Structured outputs over prompt-parsing** — Claude's response is validated against a Pydantic schema (`GroundedAnswer`), so the UI renders typed `sources[{document, page, quote}]` instead of scraping markdown.
- **Hallucination guard** — the schema includes `answerable: bool`; the system prompt instructs Claude to set it false rather than guess when the retrieved context doesn't contain the answer.
- **Runs without AWS** — if `S3_BUCKET` isn't configured, documents are archived locally, so the demo works with just two API keys.
- **Retrieval transparency** — every answer exposes the raw retrieved chunks in the UI, which makes relevance debugging (chunk size, k) visible.

## 🚀 Running it

### 1. Backend

```bash
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # add ANTHROPIC_API_KEY + COHERE_API_KEY (S3 optional)
uvicorn main:app --reload --port 8000
```

- Claude key: [platform.claude.com](https://platform.claude.com/)
- Cohere key (free trial tier works): [dashboard.cohere.com/api-keys](https://dashboard.cohere.com/api-keys)

### 2. Frontend

```bash
cd frontend
npm install
npm start               # http://localhost:4200, /api proxied to :8000
```

### 3. Try it

Upload any 10-K/annual report PDF (e.g. from [SEC EDGAR](https://www.sec.gov/cgi-bin/browse-edgar)), then ask things like:

- *"What was total revenue in the last fiscal year, and how did it change YoY?"*
- *"What risk factors are listed related to supply chain?"*
- *"What is the company's policy on related-party transactions?"*

## 📁 Project structure

| Path | Purpose |
|---|---|
| `backend/rag.py` | Ingestion pipeline + retrieval + Claude structured answering |
| `backend/storage.py` | S3 archive with local fallback |
| `backend/main.py` | FastAPI endpoints, validation, error mapping |
| `frontend/src/app/` | Angular UI: library panel, Q&A chat, citation rendering |

## 📄 License

MIT — see [LICENSE](LICENSE).
