
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from pathlib import Path
import shutil
import pymupdf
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

    document = pymupdf.open(file_path)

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

    # Save the uploaded PDF
    with file_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Extract text and create chunks
    extracted = extract_and_chunk_pdf(file_path)
    chunks = extracted["chunks"]

    if not chunks:
        raise HTTPException(
            status_code=400,
            detail="No extractable text found in the PDF."
        )

    # Generate embeddings
    processed_chunks = process_chunks(chunks)

    # Store chunks and embeddings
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

    # Convert question into an embedding
    question_embedding = generate_embedding(question)

    # Retrieve relevant passages
    retrieved_chunks = search_chunks(
        query_embedding=question_embedding,
        question=question,
        limit=3
    )
    
    print("\n--- HYBRID SEARCH RESULTS ---")

    for chunk in retrieved_chunks:
        print("Chunk ID:", chunk["id"])
        print("RRF Score:", chunk["rrf_score"])
        print("Filename:", chunk["filename"])
        print("Page:", chunk["page_number"])
        print("-----------------------------")

    if not retrieved_chunks:
        return {
            "question": question,
            "answer": "I could not find relevant information in the uploaded documents.",
            "sources": []
        }

    # Build the prompt
    prompt = build_prompt(
        question=question,
        retrieved_chunks=retrieved_chunks
    )

    # Generate the answer
    try:
        answer = generate_answer(prompt)

    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Could not generate an answer using Ollama: {exc}"
        )

    # Return the actual passages used as evidence
    sources = []

    for chunk in retrieved_chunks:
        sources.append({
            "filename": chunk["filename"],
            "page_number": chunk["page_number"],
            "excerpt": chunk["chunk_text"]
        })

    return {
        "question": question,
        "answer": answer,
        "sources": sources
    }
