"""
retriever.py — Semantic search: embed a query and retrieve the top-k most relevant chunks.
"""

import chromadb
from chromadb.utils import embedding_functions

COLLECTION_NAME = "visa_docs"
CHROMA_DIR = "./chroma_store"
EMBED_MODEL = "mxbai-embed-large"
TOP_K = 5  # number of chunks to retrieve per query


def get_collection():
    """Return the ChromaDB collection with Ollama embeddings."""
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    ollama_ef = embedding_functions.OllamaEmbeddingFunction(
        url="http://localhost:11434/api/embeddings",
        model_name=EMBED_MODEL,
    )
    return client.get_collection(name=COLLECTION_NAME, embedding_function=ollama_ef)


def retrieve(query: str, top_k: int = TOP_K) -> list[dict]:
    """
    Embed the query and return the top_k most semantically similar chunks.

    Returns:
        List of dicts with keys: 'text', 'source', 'chunk_index', 'distance'
    """
    collection = get_collection()

    results = collection.query(
        query_texts=[query],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        chunks.append({
            "text": doc,
            "source": meta.get("source", "unknown"),
            "chunk_index": meta.get("chunk_index", -1),
            "distance": round(dist, 4),
        })

    # Re-rank: sort by distance (lower = more similar for cosine)
    chunks.sort(key=lambda x: x["distance"])
    return chunks


def format_context(chunks: list[dict]) -> str:
    """Format retrieved chunks into a single context string for the LLM."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        parts.append(f"[Source {i}: {chunk['source']}]\n{chunk['text']}")
    return "\n\n---\n\n".join(parts)


if __name__ == "__main__":
    # Quick test
    query = "What documents do I need for a student visa subclass 500?"
    chunks = retrieve(query)
    print(f"Query: {query}\n")
    for c in chunks:
        print(f"[{c['source']} | chunk {c['chunk_index']} | dist={c['distance']}]")
        print(c["text"][:300])
        print()
