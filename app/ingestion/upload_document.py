from pathlib import Path
from app.ingestion.load_document import load_pdf
from app.ingestion.chunk_document import create_chunks
from app.ingestion.store_qdrant import store_chunks

pdf_path = Path(__file__).resolve().parents[1] / "documents" / "basic-text.pdf"
if not pdf_path.exists():
    raise FileNotFoundError(f"PDF file not found: {pdf_path}")

text = load_pdf(str(pdf_path))
chunks = create_chunks(text)
store_chunks(chunks)

print("Stored Successfully")