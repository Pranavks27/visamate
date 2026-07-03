"""
ingest.py — Load PDF documents, chunk them, and store embeddings in ChromaDB.

Usage:
    python src/ingest.py --docs_dir data/raw_docs/
"""

import os
import argparse
import hashlib
from pathlib import Path

import fitz  # PyMuPDF
import chromadb
from chromadb.utils import embedding_functions

# ── Config ────────────────────────────────────────────────────────────────────
CHUNK_SIZE = 512        # tokens (approx characters / 4)
CHUNK_OVERLAP = 64
COLLECTION_NAME = "visa_docs"
CHROMA_DIR = "./chroma_store"
EMBED_MODEL = "mxbai-embed-large"   # pulled via: ollama pull mxbai-embed-large


# ── Helpers ───────────────────────────────────────────────────────────────────

def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract raw text from a PDF file using PyMuPDF."""
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    doc.close()
    return text


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Split text into overlapping chunks.
    chunk_size and overlap are measured in approximate characters (chars ≈ tokens * 4).
    """
    char_size = chunk_size * 4
    char_overlap = overlap * 4

    chunks = []
    start = 0
    while start < len(text):
        end = start + char_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += char_size - char_overlap  # slide with overlap

    return chunks


def make_doc_id(source: str, chunk_index: int) -> str:
    """Generate a stable unique ID for each chunk."""
    raw = f"{source}::{chunk_index}"
    return hashlib.md5(raw.encode()).hexdigest()


# ── Main pipeline ─────────────────────────────────────────────────────────────

def ingest(docs_dir: str):
    docs_path = Path(docs_dir)
    pdf_files = list(docs_path.glob("*.pdf"))

    if not pdf_files:
        print(f"[!] No PDF files found in '{docs_dir}'")
        return

    print(f"[+] Found {len(pdf_files)} PDF(s) to ingest.")

    # Set up ChromaDB with Ollama embedding function
    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    ollama_ef = embedding_functions.OllamaEmbeddingFunction(
        url="http://localhost:11434/api/embeddings",
        model_name=EMBED_MODEL,
    )
    collection = chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=ollama_ef,
        metadata={"hnsw:space": "cosine"},
    )

    total_chunks = 0

    for pdf_file in pdf_files:
        print(f"  → Processing: {pdf_file.name}")
        text = extract_text_from_pdf(str(pdf_file))
        chunks = chunk_text(text)

        ids = [make_doc_id(pdf_file.name, i) for i in range(len(chunks))]
        metadatas = [{"source": pdf_file.name, "chunk_index": i} for i in range(len(chunks))]

        # Upsert in batches of 50 to avoid memory spikes
        batch_size = 50
        for i in range(0, len(chunks), batch_size):
            collection.upsert(
                documents=chunks[i : i + batch_size],
                ids=ids[i : i + batch_size],
                metadatas=metadatas[i : i + batch_size],
            )

        print(f"     ✓ {len(chunks)} chunks stored from {pdf_file.name}")
        total_chunks += len(chunks)

    print(f"\n[✓] Ingestion complete — {total_chunks} total chunks in ChromaDB.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest PDF docs into ChromaDB")
    parser.add_argument("--docs_dir", type=str, default="data/raw_docs/", help="Path to folder containing PDFs")
    args = parser.parse_args()
    ingest(args.docs_dir)
