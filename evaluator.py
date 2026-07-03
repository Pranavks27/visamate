"""
evaluator.py — Evaluate the RAG pipeline on a test set.

Metrics:
  - Effectiveness:  Does the answer address the question? (relevance score)
  - Reliability:    Is the answer grounded in the retrieved context? (no hallucination)
  - Transparency:   Does the answer cite its source document?

Usage:
    python src/evaluator.py
"""

import json
from pathlib import Path
from retriever import retrieve, format_context
from generator import generate

# ── Test set ──────────────────────────────────────────────────────────────────
# Add your own Q&A pairs here. ground_truth is the expected answer keyword(s).
TEST_SET = [
    {
        "query": "What is the minimum age requirement for a student visa subclass 500?",
        "ground_truth_keywords": ["no minimum age", "any age", "under 18"],
    },
    {
        "query": "Can I work while on a student visa in Australia?",
        "ground_truth_keywords": ["48 hours", "work", "fortnight", "employment"],
    },
    {
        "query": "What is the Genuine Student requirement?",
        "ground_truth_keywords": ["genuine", "intention", "study", "temporary entrant"],
    },
    {
        "query": "How do I apply for a student visa online?",
        "ground_truth_keywords": ["immiAccount", "online", "application", "lodge"],
    },
    {
        "query": "What health insurance is required for student visa holders?",
        "ground_truth_keywords": ["OSHC", "Overseas Student Health Cover", "health insurance"],
    },
]


# ── Scoring functions ─────────────────────────────────────────────────────────

def score_effectiveness(answer: str, query: str) -> float:
    """
    Heuristic: answer is effective if it's substantive (>50 chars) and
    doesn't say 'I couldn't find'. A full implementation would use an LLM judge.
    """
    if "couldn't find" in answer.lower() or len(answer.strip()) < 50:
        return 0.0
    return 1.0


def score_reliability(answer: str, context: str) -> float:
    """
    Heuristic: check what fraction of answer sentences can be traced
    back to at least one word (>6 chars) in the context.
    """
    sentences = [s.strip() for s in answer.split(".") if len(s.strip()) > 20]
    if not sentences:
        return 0.0

    grounded = 0
    for sentence in sentences:
        words = [w for w in sentence.lower().split() if len(w) > 6]
        if any(w in context.lower() for w in words):
            grounded += 1

    return round(grounded / len(sentences), 2)


def score_transparency(answer: str) -> float:
    """Answer is transparent if it mentions a source document name."""
    source_signals = ["source", ".pdf", "department", "home affairs", "immi", "[source"]
    return 1.0 if any(s in answer.lower() for s in source_signals) else 0.0


# ── Main evaluation loop ──────────────────────────────────────────────────────

def evaluate(test_set: list[dict] = TEST_SET) -> dict:
    results = []

    for i, item in enumerate(test_set, 1):
        query = item["query"]
        print(f"\n[{i}/{len(test_set)}] Query: {query}")

        chunks = retrieve(query)
        context = format_context(chunks)
        answer = generate(query, context)

        effectiveness = score_effectiveness(answer, query)
        reliability = score_reliability(answer, context)
        transparency = score_transparency(answer)

        result = {
            "query": query,
            "answer": answer[:300] + "..." if len(answer) > 300 else answer,
            "effectiveness": effectiveness,
            "reliability": reliability,
            "transparency": transparency,
        }
        results.append(result)
        print(f"  Scores → E={effectiveness:.2f} | R={reliability:.2f} | T={transparency:.2f}")

    # Aggregate
    avg_e = round(sum(r["effectiveness"] for r in results) / len(results), 2)
    avg_r = round(sum(r["reliability"]   for r in results) / len(results), 2)
    avg_t = round(sum(r["transparency"]  for r in results) / len(results), 2)

    summary = {
        "total_queries": len(results),
        "avg_effectiveness": avg_e,
        "avg_reliability":   avg_r,
        "avg_transparency":  avg_t,
        "results": results,
    }

    # Save to file
    out_path = Path("evaluation_results.json")
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\n[✓] Evaluation complete. Results saved to {out_path}")
    print(f"    Effectiveness: {avg_e:.0%} | Reliability: {avg_r:.0%} | Transparency: {avg_t:.0%}")

    return summary


if __name__ == "__main__":
    evaluate()
