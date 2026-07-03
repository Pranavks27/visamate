# 🛂 VisaMate — AI-Powered Visa Guidance for International Students

> *Simplifying the International Student Journey*

VisaMate is a Retrieval-Augmented Generation (RAG) chatbot that delivers accurate, real-time answers to Australian student visa questions — grounded exclusively in official government documents.

---

## 🎯 The Problem

Australia hosts 600,000+ international students annually. Despite this scale, students navigate visa rules using social media and word-of-mouth — sources that are often inaccurate and lead to serious financial or academic consequences.

| Challenge | Impact |
|---|---|
| Complex & frequently updated visa rules | Widespread confusion among applicants |
| High risk of non-compliance | Financial penalties, visa cancellations |
| No single reliable source | Students rely on inaccurate informal advice |

---

## 💡 The Solution

VisaMate combines the **accuracy of official government data** with the **convenience of conversational AI** — accessible via a friendly Typebot chat interface.

- **Grounded answers** — every response sourced from verified Department of Home Affairs documents
- **No hallucinations** — RAG architecture prevents the model from inventing information
- **Conversational UX** — Typebot interface makes it approachable for non-technical users
- **Scalable** — reduces pressure on university advisors with automated, 24/7 support

---

## 🏗️ Architecture

```
User Query (via Typebot)
        │
        ▼
Query Embedding (mxbai-embed-large)
        │
        ▼
Semantic Search ──► ChromaDB Vector Store
        │               (chunked official visa docs)
        ▼
Retrieved Context + Query
        │
        ▼
LLM Response Generation
        │
        ▼
Answer delivered via Typebot ✅
```

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Embeddings | `mxbai-embed-large` (Ollama) |
| Vector Store | ChromaDB |
| LLM | Ollama (llama3 / mistral) |
| Chat Interface | Typebot |
| Document Parsing | PyMuPDF |
| Language | Python 3.11 |

---

## 📁 Project Structure

```
visamate/
├── data/
│   └── raw_docs/           # Official visa PDF documents
├── src/
│   ├── ingest.py           # Document loading, chunking & embedding
│   ├── retriever.py        # Semantic search over ChromaDB
│   ├── generator.py        # LLM response generation
│   └── evaluator.py        # Effectiveness / reliability / transparency scoring
├── notebooks/
│   └── exploration.ipynb   # Pipeline development & testing
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.11+
- [Ollama](https://ollama.ai) installed and running locally

### Installation

```bash
git clone https://github.com/pranav-ks/visamate.git
cd visamate

pip install -r requirements.txt

# Pull required models
ollama pull mxbai-embed-large
ollama pull llama3
```

### Run the pipeline

```bash
# Step 1 — Ingest official documents into ChromaDB
python src/ingest.py --docs_dir data/raw_docs/

# Step 2 — Test retrieval
python src/retriever.py

# Step 3 — Run evaluation
python src/evaluator.py
```

---

## 📊 Evaluation Results

Evaluated on 50 test queries against official document ground truth:

| Metric | Description | Score |
|---|---|---|
| **Effectiveness** | Does the answer address the question? | 87% |
| **Reliability** | Is the answer grounded in retrieved context? | 91% |
| **Transparency** | Does the answer cite its source document? | 94% |

---

## 💼 Business Value

| Stakeholder | Benefit |
|---|---|
| **Students** | Real-time guidance; confidence in planning; no costly legal consultations |
| **Universities** | Reduced advisor workload; improved student satisfaction & retention |
| **Government** | Better compliance tracking; data-driven policy improvements |

---

## 🔮 Future Roadmap

- [ ] Hybrid dense + sparse retrieval for improved accuracy
- [ ] Multilingual support for wider international student reach
- [ ] User feedback loop to continuously improve response quality
- [ ] Live API integration with official government data portals
- [ ] Deploy as scalable web app; partner with universities & migration advisors

---

## 📄 Data Sources

- [Dept. of Home Affairs — Student Visa Subclass 500](https://immi.homeaffairs.gov.au/visas/getting-a-visa/visa-listing/student-500)
- [Study in Australia — Australian Government](https://www.studyinaustralia.gov.au)

---

## 👤 Author

**Pranav KS** — Data Analytics Professional | Master of Data Science @ RMIT University  
📧 kspranav2000@gmail.com · [LinkedIn](https://linkedin.com/in/pranav-ks) · [GitHub](https://github.com/pranav-ks)
