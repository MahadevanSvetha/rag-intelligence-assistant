
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from pathlib import Path
import shutil
import fitz
import httpx

from app.chunking import chunk_text
from app.processing import process_chunks
from app.embeddings import generate_embedding
from app.storage import save_chunks, search_chunks
from app.augmentation import build_prompt
from app.generation import generate_answer

app = FastAPI(title="RAG Intelligence Assistant")

DOCUMENTS_DIR = Path("documents")
DOCUMENTS_DIR.mkdir(exist_ok=True)


class QuestionRequest(BaseModel):
    question: str


def extract_and_chunk_pdf(file_path: Path) -> dict:
    """Extract text from a PDF and split it into chunks."""

    document = fitz.open(file_path)

    pages = []

    for page_number, page in enumerate(document):
        text = page.get_text()

        pages.append({
            "page": page_number + 1,
            "text": text
        })

    document.close()

    chunks = chunk_text(pages)

    return {
        "total_pages": len(pages),
        "chunks": chunks
    }


@app.get("/")
def home():
    return {"message": "RAG Intelligence Assistant is running!"}


@app.post("/upload")
def upload_pdf(file: UploadFile = File(...)):

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed."
        )

    filename = Path(file.filename).name
    file_path = DOCUMENTS_DIR / filename

    # Step 1: Save the uploaded PDF
    with file_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Step 2: Extract text and split into chunks
    extracted = extract_and_chunk_pdf(file_path)
    chunks = extracted["chunks"]

    if not chunks:
        raise HTTPException(
            status_code=400,
            detail="No extractable text found in the PDF."
        )

    # Step 3: Generate embeddings for each chunk
    processed_chunks = process_chunks(chunks)

    # Step 4: Save chunks and embeddings in PostgreSQL
    saved_count = save_chunks(filename, processed_chunks)

    return {
        "message": "PDF uploaded and processed successfully!",
        "filename": filename,
        "total_pages": extracted["total_pages"],
        "total_chunks": len(chunks),
        "chunks_saved": saved_count
    }


@app.get("/extract/{filename}")
def extract_pdf_text(filename: str):

    file_path = DOCUMENTS_DIR / Path(filename).name

    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail="PDF not found."
        )

    extracted = extract_and_chunk_pdf(file_path)

    return {
        "filename": filename,
        "total_pages": extracted["total_pages"],
        "total_chunks": len(extracted["chunks"]),
        "chunks": extracted["chunks"]
    }


@app.post("/ask")
def ask_question(request: QuestionRequest):

    question = request.question

    # Step 1: Convert the question into an embedding
    question_embedding = generate_embedding(question)

    # Step 2: Retrieve the most relevant document chunks
    retrieved_chunks = search_chunks(
        query_embedding=question_embedding,
        limit=3
    )

    if not retrieved_chunks:
        return {
            "question": question,
            "answer": "I could not find relevant information in the uploaded documents.",
            "sources": []
        }

    # Step 3: Build a prompt using the retrieved chunks
    prompt = build_prompt(
        question=question,
        retrieved_chunks=retrieved_chunks
    )

    # Step 4: Generate an answer using Qwen
    try:
        answer = generate_answer(prompt)

    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Could not generate an answer using Ollama: {exc}"
        )

    # Step 5: Collect source references
    sources = []

    for chunk in retrieved_chunks:
        source = {
            "filename": chunk["filename"],
            "page_number": chunk["page_number"]
        }

        if source not in sources:
            sources.append(source)

    return {
        "question": question,
        "answer": answer,
        "sources": sources
    }
