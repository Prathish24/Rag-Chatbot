# RAG Chatbot — README & Setup Memo

**Project:** PDF Knowledge-Base Q&A Chatbot  
**Stack:** 100 % free / open-source  
**Interface:** Terminal (run in PyCharm)

---

## What This Does

You point the chatbot at a folder of PDFs. It reads every page, splits the
text into overlapping chunks, converts each chunk into a numerical vector
(embedding), and saves everything to a local database.

When you ask a question the system:
1. Converts your question to the same kind of vector.
2. Finds the most similar chunks in the database.
3. Re-scores those chunks with a second, more precise model.
4. Feeds the best chunks plus your question to a language model.
5. Returns an answer that includes the PDF filename and page number for
   every piece of information it used.

No data ever leaves your machine.

---

## Project File Structure

```
rag_chatbot/
│
├── main.py            <- Run this to start the chatbot
├── chatbot.py         <- Orchestrates the full pipeline
├── ingestion.py       <- PDF loading, OCR, cleaning, chunking
├── embeddings.py      <- Sentence-transformer embedding wrapper
├── vector_store.py    <- ChromaDB (local vector database)
├── reranker.py        <- Cross-encoder or keyword reranker
├── generator.py       <- LLM answer generation (Ollama / HF / fallback)
├── evaluation.py      <- Latency and quality metrics
├── requirements.txt   <- All pip dependencies
├── pdfs/              <- Drop your PDF files here  (create this folder)
└── chroma_db/         <- Created automatically; holds the vector index
```

---

## Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| Python | 3.10 or 3.11 | 3.12 works too |
| pip | latest | `python -m pip install --upgrade pip` |
| Tesseract OCR | 5.x | Only needed for scanned PDFs; see below |
| Ollama (optional) | latest | Best answer quality; see below |

### Installing Tesseract (for scanned PDFs)

**Windows:**  
Download the installer from https://github.com/UB-Mannheim/tesseract/wiki  
and add the install folder (e.g. `C:\Program Files\Tesseract-OCR`) to your
PATH environment variable.

**macOS:**
```bash
brew install tesseract
```

**Ubuntu / Debian:**
```bash
sudo apt install tesseract-ocr
```

### Installing Ollama (recommended for best answers)

1. Download from https://ollama.com
2. After installation, open a terminal and run:
   ```
   ollama pull llama3
   ollama serve
   ```
3. Leave that terminal open; the chatbot will connect automatically.

If Ollama is not installed the system automatically falls back to a
HuggingFace model (Flan-T5) that runs entirely on your CPU.

---

## Setup Steps (PyCharm)

### Step 1 — Create and activate a virtual environment

Open PyCharm's built-in terminal (bottom bar) and run:

```bash
python -m venv venv
```

Then activate it:

```bash
# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

You should see (venv) at the start of your terminal prompt.

### Step 2 — Install dependencies

```bash
pip install -r requirements.txt
```

This downloads about 500 MB on first run (models are cached afterward).
It only happens once.

### Step 3 — Add your PDFs

Create a `pdfs` folder inside `rag_chatbot/` and copy at least 10 PDFs
into it. Each PDF should be at least 200 pages as per the challenge spec.

```
rag_chatbot/
    pdfs/
        document1.pdf
        document2.pdf
        ...
```

### Step 4 — Run the chatbot

In PyCharm, open `main.py` and click the green Run button, or run from
the terminal:

```bash
python main.py
```

The first time you run it, you will be asked for the PDF folder path.
Press Enter to use the default `./pdfs`.

Ingestion takes a while depending on PDF size — expect roughly 1 minute
per 200-page document on a laptop CPU.

---

## Using the Chatbot

```
You: What are the main findings in the annual report?
Assistant: I found relevant content about the annual report. Here is what the documents say: ...

Sources:
  - annual_report_2023.pdf  |  Page 14  |  Score: 0.912
  - annual_report_2023.pdf  |  Page 22  |  Score: 0.874

### Special commands

| Command | Action |
|---------|--------|
| quit    | Exit the chatbot |
| stats   | Show database statistics |
| reset   | Clear the vector database |

---

## Architecture Overview

```
PDF files
    |
    v
ingestion.py   -- pdfplumber (native text) + Tesseract (OCR fallback)
    |              clean, chunk (700 words, 150-word overlap)
    v
embeddings.py  -- sentence-transformers/all-MiniLM-L6-v2 (free, offline)
    |
    v
vector_store.py -- ChromaDB on disk (HNSW cosine similarity index)
    |
    ^ (at query time)
    |
embeddings.py  -- embed the user question
    |
vector_store.py -- retrieve top-8 candidates
    |
reranker.py    -- cross-encoder/ms-marco-MiniLM-L-6-v2  -> top-3
    |
generator.py   -- Ollama llama3 (or HF Flan-T5 fallback) -> answer + citations
```

---

## Open-Source Components

| Role                  | Library / Model                          | License           |
|-----------------------|------------------------------------------|-------------------|
| PDF text extraction   | pdfplumber                               | MIT               |
| PDF rendering         | PyMuPDF (fitz)                           | AGPL-3.0          |
| OCR                   | Tesseract + pytesseract                  | Apache-2.0        |
| Embeddings            | sentence-transformers all-MiniLM-L6-v2   | Apache-2.0        |
| Reranker              | cross-encoder ms-marco-MiniLM-L-6-v2     | Apache-2.0        |
| Vector DB             | ChromaDB                                 | Apache-2.0        |
| LLM (option A)        | Ollama + llama3                          | Meta Llama 3 Comm.|
| LLM (option B)        | google/flan-t5-base                      | Apache-2.0        |

---

## Performance Tuning

### Latency target: 2-5 seconds

The main bottleneck is the language model generation step.

- Ollama with llama3: typically 2-8 s on CPU; under 2 s with a GPU.
- Flan-T5-base: typically 3-10 s on CPU.
- Verbatim fallback: under 1 s always.

To force a specific backend set an environment variable before running:

```
# Windows
set GENERATOR_BACKEND=ollama

# macOS / Linux
export GENERATOR_BACKEND=ollama
```

Valid values: `ollama`, `hf`, `fallback`.

### Improving embedding quality

Edit `embeddings.py` and change `DEFAULT_MODEL` to:
- `BAAI/bge-small-en-v1.5` for better English quality
- `thenlper/gte-small` for multilingual documents

### Improving answer quality

Edit `generator.py` OllamaGenerator and change the model to
`mistral`, `gemma2`, or any other model pulled via Ollama.

---

## Running the Evaluator

```bash
python evaluation.py
```

This reports:
- Latency p50 / p95 across a sample question set
- Citation accuracy (fraction of answers that include a source)
- R@3 keyword proxy (retrieval hit rate)

---

## Troubleshooting

**ModuleNotFoundError** — Make sure your virtual environment is activated
and you have run `pip install -r requirements.txt`.

**Tesseract not found** — Install Tesseract (see Prerequisites above) and
make sure it is on your system PATH.

**Ollama connection refused** — Start the Ollama server with `ollama serve`
in a separate terminal, or set `GENERATOR_BACKEND=hf` to skip Ollama.

**ChromaDB migration warning** — Safe to ignore; ChromaDB automatically
migrates older data formats.

**Slow ingestion** — Normal for large PDFs on the first run. Embeddings
are persisted so subsequent runs skip this step entirely.

**Out of memory with HF model** — Switch to a smaller model or use
the verbatim fallback: set `GENERATOR_BACKEND=fallback`.

---

## Deliverables Checklist (from challenge spec)

- Ingests minimum 10 PDFs, each >= 200 pages
- Free / open-source embedding model (all-MiniLM-L6-v2)
- Free / open-source vector DB (ChromaDB with HNSW index)
- Native text extraction (pdfplumber)
- OCR for scanned pages (Tesseract)
- Chunking with overlap (700 words, 150-word overlap)
- Metadata per chunk (PDF id, filename, page number)
- Top-K retrieval with scores
- Reranking (cross-encoder)
- RAG generation with provenance citations
- End-to-end latency target 2-5 seconds
- Evaluation metrics (latency p95, R@k, citation accuracy)
- Reproducible (precomputed embeddings, deterministic chunking)
