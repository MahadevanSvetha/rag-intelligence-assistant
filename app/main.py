
from fastapi import FastAPI, UploadFile, File, HTTPException
from pathlib import Path
import shutil
import fitz

from app.chunking import chunk_text

# Create the FastAPI application
app = FastAPI(title="RAG Intelligence Assistant")

# Create the folder for uploaded PDFs
DOCUMENTS_DIR = Path("documents")
DOCUMENTS_DIR.mkdir(exist_ok=True)


# 1. Home endpoint
@app.get("/")
def home():
    return {
        "message": "RAG Intelligence Assistant is running!"
    }


# 2. PDF upload endpoint
@app.post("/upload")
def upload_pdf(file: UploadFile = File(...)):
    # Check that the uploaded file is a PDF
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed."
        )

    # Create the destination path
    file_path = DOCUMENTS_DIR / Path(file.filename).name

    # Save the uploaded PDF
    with file_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    return {
        "message": "PDF uploaded successfully!",
        "filename": file.filename
    }


# 3. PDF text extraction and chunking endpoint
@app.get("/extract/{filename}")
def extract_pdf_text(filename: str):
    # Find the uploaded PDF
    file_path = DOCUMENTS_DIR / Path(filename).name

    # Check whether the file exists
    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail="PDF not found."
        )

    # Open the PDF
    document = fitz.open(file_path)

    # Extract text from every page
    pages = []

    for page_number, page in enumerate(document):
        text = page.get_text()

        pages.append({
            "page": page_number + 1,
            "text": text
        })

    document.close()

    # Split each page into chunks while preserving page numbers
    chunks = chunk_text(pages)

    return {
        "filename": filename,
        "total_pages": len(pages),
        "total_chunks": len(chunks),
        "chunks": chunks
    }
