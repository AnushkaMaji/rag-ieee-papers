# RAG Pipeline over IEEE Pothole Detection Papers

A Retrieval-Augmented Generation (RAG) pipeline that lets you ask natural language questions and get answers grounded in two first-author IEEE research papers on pothole detection.

## Architecture
papers/ (PDF)
↓ PyMuPDF (text extraction)
↓ sentence-transformers (local embeddings)
↓ ChromaDB (vector store, persisted to disk)
↓ FastAPI /query endpoint
↓ Groq / Llama 3.3 70B (LLM inference)
↓ JSON response (answer + sources + tokens used)
↕
Prometheus (latency, request count, token usage)

## Stack

| Component | Tool |
|-----------|------|
| PDF extraction | PyMuPDF |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Vector store | ChromaDB |
| LLM inference | Groq API (Llama 3.3 70B) |
| API serving | FastAPI + Uvicorn |
| Monitoring | Prometheus |
| Containerization | Docker + docker-compose |

## Project Structure
rag-ieee-papers/
├── papers/             # IEEE PDFs
├── chroma_db/          # Persisted vector store
├── ingest.py           # PDF extraction + embedding + storage
├── app.py              # FastAPI app with /query and /metrics
├── metrics.py          # Prometheus counters and histograms
├── requirements.txt
├── Dockerfile
├── docker-compose.yml  # rag-api + prometheus services
├── prometheus.yml      # Prometheus scrape config
└── .env                # GROQ_API_KEY (not committed)

## Quickstart

### 1. Clone and set up environment

```bash
git clone https://github.com/AnushkaMaji/rag-ieee-papers.git
cd rag-ieee-papers
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

### 2. Add your Groq API key

```bash
echo "GROQ_API_KEY=your_key_here" > .env
```

Get a free key at [console.groq.com](https://console.groq.com)

### 3. Add your PDFs

Place your PDF files in the `papers/` directory.

### 4. Ingest papers

```bash
python ingest.py
```

### 5. Run locally

```bash
uvicorn app:app --reload --port 8000
```

### 6. Run with Docker

```bash
docker-compose up
```

## API Endpoints

### `GET /health`
```json
{"status": "ok"}
```

### `POST /query`
```json
// Request
{
  "question": "What ML models were used for pothole detection?",
  "n_results": 3
}

// Response
{
  "answer": "The models used include...",
  "sources": ["icces2024.pdf", "irtm2024.pdf"],
  "tokens_used": 2670
}
```

### `GET /metrics`
Prometheus metrics endpoint — scraped every 15s by the Prometheus container.

## Monitoring

Prometheus runs at `http://localhost:9090`. Tracked metrics:

- `rag_request_count_total` — total requests per endpoint
- `rag_request_latency_seconds` — end-to-end latency histogram
- `rag_token_usage_total` — cumulative Groq tokens used

## Papers

- **ICCES 2024** — *Designing of Smart Pothole Detection System* (sensor fusion + ML classifiers)
- **IRTM 2024** — *Real-Time Pothole Detection Using Deep Learning* (YOLOv4 vs YOLOv3 vs SSD)

Both papers by Anushka Maji (first author).

## Author

**Anushka Maji** — [github.com/AnushkaMaji](https://github.com/AnushkaMaji)