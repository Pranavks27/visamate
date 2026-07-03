"""
app.py — FastAPI backend for VisaMate.

Typebot sends a POST request with the user's query.
This server retrieves relevant chunks and returns a generated answer.

Run:
    uvicorn app:app --host 0.0.0.0 --port 8000
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.retriever import retrieve, format_context
from src.generator import generate

app = FastAPI(title="VisaMate API", version="1.0.0")

# Allow Typebot (and local dev) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    query: str
    top_k: int = 5


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    chunks_retrieved: int


@app.get("/health")
def health():
    return {"status": "ok", "service": "VisaMate RAG API"}


@app.post("/ask", response_model=QueryResponse)
def ask(request: QueryRequest):
    """
    Main endpoint called by Typebot.
    1. Retrieve top-k relevant chunks from ChromaDB
    2. Generate an answer using the LLM
    3. Return answer + source citations
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    # Retrieve
    chunks = retrieve(request.query, top_k=request.top_k)
    if not chunks:
        return QueryResponse(
            answer=(
                "I couldn't find relevant information in the official documents. "
                "Please visit immi.homeaffairs.gov.au for the most accurate guidance."
            ),
            sources=[],
            chunks_retrieved=0,
        )

    # Generate
    context = format_context(chunks)
    answer = generate(request.query, context)

    # Unique sources cited
    sources = list({c["source"] for c in chunks})

    return QueryResponse(
        answer=answer,
        sources=sources,
        chunks_retrieved=len(chunks),
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
