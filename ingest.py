import fitz  # PyMuPDF
import os
from sentence_transformers import SentenceTransformer
import chromadb

PAPERS_DIR = "papers"
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "ieee_papers"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

def extract_text(pdf_path):
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    return text

def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i:i+chunk_size])
        chunks.append(chunk)
        i += chunk_size - overlap
    return chunks

def main():
    print("Loading embedding model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    print("Connecting to ChromaDB...")
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_or_create_collection(COLLECTION_NAME)

    for filename in os.listdir(PAPERS_DIR):
        if not filename.endswith(".pdf"):
            continue
        pdf_path = os.path.join(PAPERS_DIR, filename)
        print(f"Processing {filename}...")
        text = extract_text(pdf_path)
        chunks = chunk_text(text)
        print(f"  {len(chunks)} chunks generated")
        embeddings = model.encode(chunks).tolist()
        ids = [f"{filename}_{i}" for i in range(len(chunks))]
        metadatas = [{"source": filename, "chunk": i} for i in range(len(chunks))]
        collection.add(documents=chunks, embeddings=embeddings, ids=ids, metadatas=metadatas)
        print(f"  Stored in ChromaDB")

    print("Ingestion complete!")

if __name__ == "__main__":
    main()