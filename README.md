# StudyAI — Local RAG Study Assistant

**Turn lecture PDFs into searchable knowledge and interactive study materials, entirely through local inference.**

StudyAI is a Python/Flask application that combines multilingual retrieval-augmented generation (RAG) with a locally hosted language model. It was designed for studying German university lecture notes in English on consumer hardware, without a paid inference API.

![StudyAI document workspace](docs/screenshots/workspace.png)

## Features

- PDF upload and text extraction, with validation and a 20 MB request limit.
- Document question answering with inspectable PDF page references and source passages.
- Multilingual semantic search using E5 embeddings and in-memory Qdrant.
- Optional cross-encoder reranking of retrieved passages.
- On-demand summaries, flashcards and practice quizzes with retries and partial-result handling.
- Responsive dark-themed workspace with loading states and expandable answers.

## Architecture

```mermaid
flowchart TD
    A[Lecture PDF] --> B[Flask upload and text extraction]
    B --> C[Page-aware chunking]
    C --> D[Multilingual E5 embeddings]
    D --> E[(In-memory Qdrant index)]
    Q[User question] --> F[Query embedding]
    F --> E
    E --> G[Dense retrieval]
    G -->|Fast mode: top 5| I[Grounded prompt]
    G -->|Reranked mode: top 12| H[Multilingual cross-encoder]
    H -->|Top 5| I
    I --> J[Ollama / Llama 3.2 3B]
    J --> K[Answer and validated source IDs]
    K --> L[Answer with PDF page references]
    B --> M[Full-document study chunks]
    M --> N[Local LLM: focused JSON generation]
    N --> O[Retry and partial-result handling]
    O --> P[Summary / Flashcards / Quiz]
```

The retrieval index is built lazily when the first question is asked. A bounded cache retains up to two document indexes. Each index is isolated and uses cosine similarity over normalized embeddings. The optional reranker scores question–passage pairs before selecting the final context. Generated source IDs are checked against the retrieved passages; this validates reference membership, not factual entailment.

Study material generation is a separate full-document workflow rather than top-k retrieval. Each section is processed independently, with one retry for recoverable failures and visible warnings when only partial results are available.

## Retrieval evaluation

A development benchmark compares a lexical keyword-overlap baseline, dense retrieval and dense retrieval with reranking. It contains **24 questions over 20 German passages**, evaluated at K=5, with a candidate pool of 12 for reranking.

| Method | Recall@5 | MRR@5 | nDCG@5 | Mean retrieval latency |
|---|---:|---:|---:|---:|
| Keyword overlap | 0.312 | 0.264 | 0.265 | 0.1 ms |
| Dense retrieval | 1.000 | 0.979 | 0.985 | 17.7 ms |
| Dense + reranking | 1.000 | 0.979 | 0.976 | 76.5 ms |

Measured on a MacBook Air with 8 GB RAM. Index construction, including the first embedding call, took 9,225.1 ms. Retrieval timings exclude LLM answer generation.

Dense retrieval substantially outperformed the simple keyword baseline on this dataset. Reranking did not improve ranking metrics in this run and increased latency, so dense retrieval is the default. These results are from a small handcrafted development dataset, not an independent benchmark or evidence of perfect answer accuracy.

Reproduce the benchmark:

```bash
python -m evaluation.benchmark --k 5 --candidates 12
```

## Technology stack

| Layer | Technology |
|---|---|
| Application | Python 3.12, Flask, Jinja2 |
| Frontend | HTML, CSS, JavaScript |
| PDF extraction | PyPDF2 |
| Embeddings | `intfloat/multilingual-e5-small` |
| Vector search | Qdrant Client, in-memory mode |
| Reranker | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` |
| Local inference | Ollama, `llama3.2:3b` |
| Output rendering | Markdown, Bleach |
| Evaluation and testing | pytest, Recall, MRR, nDCG |

## Getting started

Prerequisites: Python 3.12, Git and [Ollama](https://ollama.com/download). An internet connection is needed initially to install dependencies and download model weights.

```bash
git clone https://github.com/DenisBallgjini/ai-study-assistant.git
cd ai-study-assistant
git switch feature/rag-engine
python3 -m venv .venv
source .venv/bin/activate
python -m pip install flask PyPDF2 ollama markdown bleach
python -m pip install -r requirements-rag.txt
ollama pull llama3.2:3b
```

Make sure Ollama is running (start the desktop app or run `ollama serve` in a separate terminal if needed). Then start StudyAI:

```bash
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000), upload a text-based PDF, and choose a question or study material type. The first retrieval request can be slower because it loads the embedding model and constructs the index. The reranker loads only when needed.

To use a different locally installed Ollama model, set `OLLAMA_MODEL` before starting Flask. The default and tested generation model is `llama3.2:3b`.

![StudyAI PDF upload interface](docs/screenshots/upload.png)

## Repository structure

```text
ai-study-assistant/
├── app.py                 # Flask routes, PDF extraction and rendering
├── study_material.py      # Focused generation, retries, partial results
├── rag/                   # Chunking, embeddings, retrieval, reranking, answers
├── evaluation/            # Dataset, metrics and benchmark runner
├── scripts/               # RAG smoke checks
├── templates/             # Jinja2 views
├── static/                # CSS and JavaScript
├── tests/                 # Automated regression tests
├── docs/screenshots/      # Application screenshots
└── requirements-rag.txt   # Retrieval and testing dependencies
```

## Testing

```bash
python -m pytest -q
```

Latest reported local run: **26 passed in 0.84 seconds**. Coverage includes document validation and isolation, retrieval orchestration, source handling, generation parsing, retries and partial results. Mock-based tests verify application behavior, not the factual accuracy of live model output.

## Limitations

- The compact local model can hallucinate, misinterpret technical details, produce inconsistent Markdown or switch languages. Verify generated notes against the original lecture.
- Source references indicate retrieved evidence selected by the model; they are not a guarantee of factual correctness.
- Scanned PDFs without extractable text are unsupported; OCR and diagram interpretation are not implemented.
- Full-document generation can take several minutes, especially when retries are required.
- Uploaded PDFs remain on local disk; vector indexes are in memory. This is a local single-user prototype, not a production multi-tenant service.
- The benchmark is small and handcrafted. Retrieval scores do not measure end-to-end answer quality.
- PyPDF2 currently emits a deprecation warning; migration to pypdf is outside the current scope.

## Author

Denis Ballgjini — Computer Engineering student exploring applied AI engineering, information retrieval and local LLM applications.
