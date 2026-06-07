import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import chromadb
from groq import Groq
from dotenv import load_dotenv
from metrics import (
    REQUEST_COUNT, REQUEST_LATENCY, TOKEN_USAGE, track_time
)
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
import time

load_dotenv()

app = FastAPI(title="RAG over IEEE Pothole Papers")

# Mount Prometheus metrics endpoint
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from fastapi.responses import Response

@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

# Load models and DB at startup
print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

print("Connecting to ChromaDB...")
client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_or_create_collection("ieee_papers")

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

class QueryRequest(BaseModel):
    question: str
    n_results: int = 3

class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    tokens_used: int

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    start = time.time()
    REQUEST_COUNT.labels(endpoint="/query").inc()

    # Embed the question
    query_embedding = model.encode([request.question]).tolist()[0]

    # Retrieve top-k chunks from ChromaDB
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=request.n_results
    )

    chunks = results["documents"][0]
    sources = [m["source"] for m in results["metadatas"][0]]
    context = "\n\n".join(chunks)

    # Call Groq LLM
    prompt = f"""You are an expert on pothole detection research.
Use the following context from IEEE papers to answer the question.

Context:
{context}

Question: {request.question}

Answer:"""

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=512
    )

    answer = response.choices[0].message.content
    tokens = response.usage.total_tokens
    TOKEN_USAGE.inc(tokens)

    latency = time.time() - start
    REQUEST_LATENCY.labels(endpoint="/query").observe(latency)

    return QueryResponse(answer=answer, sources=sources, tokens_used=tokens)