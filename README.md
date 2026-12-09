# Multi-Document Financial & Research QA Agent

A Retrieval-Augmented Generation (RAG) system built with **LangChain**, **Sentence-Transformers**, **FAISS**, **Gemini 2.5 Flash**, and **Streamlit** that answers complex cross-document financial and research queries with page-level inline citations and hallucination guardrails.

> **Live Demo:** `[Add your Streamlit Cloud URL here after deploying]`

---

## Key Features

- **Multi-PDF Ingestion with Page Metadata:** Parses multi-page PDF reports and attaches clean `source_file` and 1-indexed `page_number` metadata to every overlapping chunk.
- **Zero-Rate-Limit Local Embeddings:** Uses normalized `sentence-transformers/all-MiniLM-L6-v2` embeddings persisted in a local **FAISS** index for millisecond semantic retrieval without external embedding API bottlenecks.
- **MMR Cross-Document Retrieval:** Uses Maximal Marginal Relevance (`MMR`) with metadata filtering so users can compare across all uploaded documents or restrict queries to specific reports.
- **Strict Grounding & Citation Enforcement:** Prompts `gemini-2.5-flash` at low temperature (`0.1`) to cite `[File: <name>, Page <num>]` inline and abstain when answers are absent from the source text.
- **Automated Retrieval & Citation Benchmark:** Includes `src/evaluate.py` to measure `Hit Rate@K`, `MRR@K`, citation compliance, negative abstention accuracy, and end-to-end latency.

---

## System Architecture

```text
PDF Reports (data/raw/)
       │
       ▼
PyPDFLoader + RecursiveCharacterTextSplitter (chunk_size=1000, overlap=200)
       │  [Metadata: source_file, page_number, chunk_id]
       ▼
Sentence-Transformers (all-MiniLM-L6-v2, L2-normalized) ──► FAISS Vector Store
                                                                  │
User Query ──► MMR Retriever (top_k=5, optional doc filter) ◄─────┘
                    │
                    ▼
        Context + Strict Grounding Prompt ──► Gemini 2.5 Flash
                                                    │
                                                    ▼
                              Cited Answer + Source Page Snippets (Streamlit UI)
```

---

## Evaluation Benchmark (`src/evaluate.py`)

Benchmarked across multi-page financial/research PDFs (`top_k=5`, `MMR` enabled):

| Metric | Result | Description |
| :--- | :---: | :--- |
| **Hit Rate@5 (Recall@5)** | `[e.g., 87.5%]` | Target document & exact page retrieved within top-5 chunks |
| **MRR@5** | `[e.g., 0.78]` | Mean Reciprocal Rank of the ground-truth source page |
| **Citation Compliance** | `[e.g., 100%]` | Responses containing valid inline `[File, Page]` tags |
| **Negative Abstention Rate** | `[e.g., 100%]` | Out-of-scope queries properly declined without hallucination |
| **Avg. FAISS Retrieval Latency** | `[e.g., 18.4 ms]` | Pure vector search time per query on CPU |
| **Avg. End-to-End Latency** | `[e.g., 2.1 s]` | Retrieval + Gemini synthesis latency |

---

## Project Structure

```text
fin-doc-rag-agent/
├── data/
│   ├── raw/                  # Input PDF documents
│   ├── vectorstore/          # Persisted FAISS index files
│   └── eval_report.json      # Saved benchmark evaluation metrics
├── src/
│   ├── config.py             # Paths, model identifiers, and chunking hyperparameters
│   ├── ingestion.py          # Multi-PDF loading and metadata-preserving text chunking
│   ├── vectorstore.py        # Sentence-Transformer embeddings + FAISS build/load
│   ├── retriever.py          # MMR retrieval, document filtering, and citation formatting
│   ├── qa_chain.py           # LangChain + Gemini grounded QA pipeline
│   └── evaluate.py           # Hit Rate@K, MRR@K, citation, and latency benchmark
├── app.py                    # Streamlit web application
├── requirements.txt          # Python dependencies
└── .env.example              # Environment variable template
```

---

## Local Setup & Usage

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/parmar204/fin-doc-rag-agent.git](https://github.com/parmar204/fin-doc-rag-agent.git)
   cd fin-doc-rag-agent
   ```

2. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   ```bash
   cp .env.example .env
   # Add your Gemini API key inside .env:
   # GOOGLE_API_KEY=your_actual_key_here
   ```

4. **Launch the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

5. **Run the evaluation benchmark (optional):**
   ```bash
   python -m src.evaluate
   ```