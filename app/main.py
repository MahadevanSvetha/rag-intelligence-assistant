
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel, Field
from pathlib import Path
import shutil
import pymupdf
import httpx

from sqlalchemy.exc import SQLAlchemyError

from app.chunking import chunk_text
from app.processing import process_chunks
from app.embeddings import generate_embedding
from app.storage import save_chunks, search_chunks
from app.augmentation import build_prompt
from app.generation import generate_answer


app = FastAPI(
    title="RAG Intelligence Assistant",
    description="A document-based question answering system using hybrid retrieval."
)

DOCUMENTS_DIR = Path("documents")
DOCUMENTS_DIR.mkdir(exist_ok=True)

MAX_FILE_SIZE = 20 * 1024 * 1024


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


def extract_and_chunk_pdf(file_path: Path) -> dict:
    """Extract text from a PDF and split it into chunks."""

    pages = []

    try:
        with pymupdf.open(file_path) as document:
            for page_number, page in enumerate(document):
                text = page.get_text().strip()

                if text:
                    pages.append({
                        "page": page_number + 1,
                        "text": text
                    })

    except (pymupdf.FileDataError, ValueError) as exc:
        raise ValueError("The uploaded file is not a readable PDF.") from exc

    chunks = chunk_text(pages)

    return {
        "total_pages": len(pages),
        "chunks": chunks
    }


@app.get("/")
def home():
    return {
        "message": "RAG Intelligence Assistant is running!",
        "status": "healthy"
    }


@app.post("/upload")
def upload_pdf(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed."
        )

    filename = Path(file.filename.replace("\\", "/")).name

    file_path = DOCUMENTS_DIR / filename

    try:
        file.file.seek(0, 2)
        file_size = file.file.tell()
        file.file.seek(0)

        if file_size == 0:
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is empty."
            )

        if file_size > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="PDF exceeds the 20 MB upload limit."
            )

        with file_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        extracted = extract_and_chunk_pdf(file_path)
        chunks = extracted["chunks"]

        if not chunks:
            file_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=400,
                detail="No extractable text found in the PDF."
            )

        processed_chunks = process_chunks(chunks)

        saved_count = save_chunks(filename, processed_chunks)

        return {
            "message": "PDF uploaded and processed successfully.",
            "filename": filename,
            "total_pages": extracted["total_pages"],
            "total_chunks": len(chunks),
            "chunks_saved": saved_count
        }

    except HTTPException:
        raise

    except httpx.HTTPError:
        raise HTTPException(
            status_code=502,
            detail="Could not generate embeddings using Ollama."
        )

    except SQLAlchemyError:
        raise HTTPException(
            status_code=503,
            detail="Could not save document chunks to the database."
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while processing the PDF."
        )

    finally:
        file.file.close()


@app.get("/extract/{filename}")
def extract_pdf_text(filename: str):
    safe_filename = Path(filename.replace("\\", "/")).name
    file_path = DOCUMENTS_DIR / safe_filename

    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail="PDF not found."
        )

    try:
        extracted = extract_and_chunk_pdf(file_path)

        return {
            "filename": safe_filename,
            "total_pages": extracted["total_pages"],
            "total_chunks": len(extracted["chunks"]),
            "chunks": extracted["chunks"]
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )


@app.post("/ask")
def ask_question(request: QuestionRequest):
    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    try:
        question_embedding = generate_embedding(question)

        retrieved_chunks = search_chunks(
            query_embedding=question_embedding,
            question=question,
            limit=3
        )

        if not retrieved_chunks:
            return {
                "question": question,
                "answer": (
                    "I could not find relevant information "
                    "in the uploaded documents."
                ),
                "sources": []
            }

        prompt = build_prompt(
            question=question,
            retrieved_chunks=retrieved_chunks
        )

        answer = generate_answer(prompt)

        sources = [
            {
                "filename": chunk["filename"],
                "page_number": chunk["page_number"],
                "excerpt": chunk["chunk_text"]
            }
            for chunk in retrieved_chunks
        ]

        return {
            "question": question,
            "answer": answer,
            "sources": sources
        }

    except httpx.HTTPError:
        raise HTTPException(
            status_code=502,
            detail="Could not communicate with Ollama."
        )

    except SQLAlchemyError:
        raise HTTPException(
            status_code=503,
            detail="Database search failed."
        )
