"""
generator.py — Build a RAG prompt from retrieved context and generate an answer via Ollama.
"""

import requests
import json

OLLAMA_URL = "http://localhost:11434/api/generate"
LLM_MODEL = "llama3"  # change to "mistral" or any model you've pulled

SYSTEM_PROMPT = """You are an expert assistant for Australian student visa (Subclass 500) queries.
Answer ONLY using the provided context from official Australian Department of Home Affairs documents.
If the answer is not in the context, say: "I couldn't find that in the official documents. Please check immi.homeaffairs.gov.au directly."
Always cite the source document at the end of your answer.
Be concise, accurate, and helpful."""


def build_prompt(query: str, context: str) -> str:
    return f"""Use the following official document excerpts to answer the question.

CONTEXT:
{context}

QUESTION:
{query}

ANSWER:"""


def generate(query: str, context: str, model: str = LLM_MODEL) -> str:
    """
    Send query + context to Ollama and stream back the response.

    Args:
        query:   The user's question
        context: Retrieved document chunks (formatted string)
        model:   Ollama model name

    Returns:
        The LLM's answer as a string
    """
    prompt = build_prompt(query, context)

    payload = {
        "model": model,
        "system": SYSTEM_PROMPT,
        "prompt": prompt,
        "stream": True,
    }

    response = requests.post(OLLAMA_URL, json=payload, stream=True)
    response.raise_for_status()

    full_answer = ""
    for line in response.iter_lines():
        if line:
            chunk = json.loads(line)
            token = chunk.get("response", "")
            full_answer += token
            print(token, end="", flush=True)  # stream to terminal
            if chunk.get("done"):
                break

    print()  # newline after streaming
    return full_answer


if __name__ == "__main__":
    # Quick test (requires retriever)
    from retriever import retrieve, format_context

    query = "How long is an Australian student visa valid for?"
    chunks = retrieve(query)
    context = format_context(chunks)
    answer = generate(query, context)
    print("\n--- Answer ---")
    print(answer)
