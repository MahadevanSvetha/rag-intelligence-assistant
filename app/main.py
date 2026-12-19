
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from pathlib import Path
import shutil
import fitz
import httpx

from app.chunking import chunk_text
from app.embeddings import generate_embedding
from app.storage import search_chunks
from app.augmentation import build_prompt
from app.generation import generate_answer


# Create the FastAPI application
app = FastAPI(title="RAG Intelligence Assistant")

# Create the folder for uploaded PDFs
DOCUMENTS_DIR = Path("documents")
DOCUMENTS_DIR.mkdir(exist_ok=True)


# Define the structure of a question request
class QuestionRequest(BaseModel):
    question: str


# 1. Home endpoint
@app.get("/")
def home():
    return {
        "message": "RAG Intelligence Assistant is running!"
    }


# 2. PDF upload endpoint
@app.post("/upload")
def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed."
        )

    file_path = DOCUMENTS_DIR / Path(file.filename).name

    with file_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    return {
        "message": "PDF uploaded successfully!",
        "filename": file.filename
    }


# 3. PDF text extraction and chunking endpoint
@app.get("/extract/{filename}")
def extract_pdf_text(filename: str):
    file_path = DOCUMENTS_DIR / Path(filename).name

    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail="PDF not found."
        )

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
        "filename": filename,
        "total_pages": len(pages),
        "total_chunks": len(chunks),
        "chunks": chunks
    }


# 4. Question-answering endpoint
@app.post("/ask")
def ask_question(request: QuestionRequest):

    question = request.question

    # Step 1: Convert question into an embedding
    question_embedding = generate_embedding(question)

    # Step 2: Retrieve relevant chunks from PostgreSQL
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

    # Step 3: Build the augmented prompt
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
