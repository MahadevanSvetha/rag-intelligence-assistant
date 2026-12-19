# Enterprise RAG Intelligence Assistant

A document question-answering system built with Retrieval-Augmented Generation (RAG). It allows users to upload PDF documents and ask natural-language questions, returning answers grounded in retrieved passages with source references.

## Features

- **PDF ingestion:** Upload PDFs through a FastAPI endpoint.
- **Text extraction and chunking:** Extract document text and split it into smaller passages.
- **Vector embeddings:** Generate embeddings locally using Ollama and Nomic Embed.
- **Hybrid retrieval:** Combine semantic search and PostgreSQL full-text search using Reciprocal Rank Fusion (RRF).
- **Answer generation:** Use a locally hosted Qwen model to generate answers from retrieved context.
- **Source references:** Return document filenames, page numbers and supporting excerpts.
- **Relevance filtering:** Avoid generating answers when retrieved context is not sufficiently relevant.
- **Duplicate handling:** Replace previously indexed chunks when a document with the same filename is uploaded again.
- **Retrieval evaluation:** Compare semantic, keyword and hybrid retrieval using Recall@5, Precision@5 and Mean Reciprocal Rank (MRR).

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python |
| API | FastAPI |
| LLM | Qwen3 4B |
| Embeddings | Nomic Embed Text |
| Model runtime | Ollama |
| Database | PostgreSQL 17 |
| Vector search | pgvector |
| Full-text search | PostgreSQL tsvector and GIN index |
| Retrieval ranking | Reciprocal Rank Fusion |
| PDF processing | PyMuPDF |
| Database access | SQLAlchemy |
| Containerisation | Docker Compose |

## Architecture

```text
                 PDF Upload
                     |
                     v
             Text Extraction
                     |
                     v
                Chunking
                     |
                     v
            Embedding Generation
                     |
                     v
          PostgreSQL + pgvector
                     |
                     |
User Question ------+
       |
       v
Question Embedding
       |
       v
  Hybrid Retrieval
  /             \
Semantic       Keyword
Search         Search
  \             /
       |
       v
Reciprocal Rank Fusion
       |
       v
Retrieved Context
       |
       v
   Qwen3 LLM
       |
       v
Answer + Source References
```

## Prerequisites

Install the following:

- Python 3.13
- Docker Desktop
- Ollama

## Setup

### 1. Clone the repository

```powershell
git clone https://github.com/MahadevanSvetha/rag-intelligence-assistant.git
cd rag-intelligence-assistant
```

### 2. Create and activate a virtual environment

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

### 4. Download the Ollama models

Make sure Ollama is installed and running.

```powershell
ollama pull nomic-embed-text
ollama pull qwen3:4b
```

### 5. Start PostgreSQL

Start Docker Desktop, then run:

```powershell
docker compose up -d
```

This starts PostgreSQL with the pgvector extension using the configuration in `docker-compose.yml`.

The current database configuration is intended for local development.

### 6. Start the API

From the project root, run:

```powershell
uvicorn app.main:app --reload
```

The API will be available at:

- API: http://127.0.0.1:8000
- Interactive API documentation: http://127.0.0.1:8000/docs

## Using the API

The interactive Swagger UI at `/docs` can be used to test the endpoints.

### Upload a PDF

Use `POST /upload` to upload a PDF document.

The application extracts its text, creates chunks, generates embeddings and stores the resulting data in PostgreSQL.

### Ask a question

Use `POST /ask` to submit a natural-language question.

The application retrieves relevant passages, combines the retrieval rankings, and generates an answer using the retrieved context.

The response includes source document information and page references.

## Retrieval Evaluation

The project includes `evaluate_retrieval.py` to compare three retrieval approaches:

1. Semantic search
2. Keyword search
3. Hybrid search using Reciprocal Rank Fusion

The evaluation uses manually labelled relevant chunks from the RAG research paper.

Run:

```powershell
python evaluate_retrieval.py
```

The script reports:

- **Recall@5:** Proportion of relevant chunks retrieved in the top five results.
- **Precision@5:** Proportion of the top five results that are relevant.
- **MRR:** Mean Reciprocal Rank, measuring how highly the first relevant result is ranked.

### Evaluation Results

Results from the current manually labelled test set:

| Retrieval Method | Recall@5 | Precision@5 | MRR |
|---|---:|---:|---:|
| Semantic | 0.870 | 0.520 | 1.000 |
| Keyword | 0.373 | 0.200 | 0.470 |
| Hybrid (RRF) | 0.613 | 0.360 | 0.767 |

Semantic search performed best on this particular evaluation set. Hybrid retrieval improved on keyword search but did not outperform semantic search.

These results are indicative rather than conclusive: the evaluation set is small, manually labelled and based on a single research paper.

To inspect individual semantic and keyword rankings, run:

```powershell
python test_search.py
```

## Project Structure

```text
rag-intelligence-assistant/
│
├── app/
│   ├── augmentation.py
│   ├── chunking.py
│   ├── database.py
│   ├── embeddings.py
│   ├── generation.py
│   ├── main.py
│   ├── processing.py
│   └── storage.py
│
├── documents/
├── evaluate_retrieval.py
├── test_search.py
├── requirements.txt
├── docker-compose.yml
└── README.md
```

## Limitations

- Uses locally hosted language and embedding models.
- Retrieval evaluation currently covers a small manually labelled dataset.
- Retrieval relevance depends on chunking, ranking and relevance-threshold settings.
- The current implementation is a local prototype rather than a production deployment.
