from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from pydantic import BaseModel
from typing import Optional, Dict, List
import asyncio
from pathlib import Path

from app.services.rag_service import ask_question
from app.ingestion.load_document import load_pdf
from app.ingestion.chunk_document import create_chunks
from app.ingestion.store_qdrant import store_chunks
from app.config.settings import COLLECTION_NAME

router = APIRouter()


class QuestionRequest(BaseModel):
    question: str

@router.post("/upload")
async def upload(file: UploadFile = File(...)) -> Dict[str, str]:
    dest_dir = Path(__file__).resolve().parents[1] / "documents"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / file.filename

    # Save uploaded file
    content = await file.read()
    with open(dest_path, "wb") as f:
        f.write(content)

    max_retries = 5
    initial_retry_delay_seconds = 2
    for attempt in range(max_retries):
        try:
            text = load_pdf(str(dest_path))
            chunks = create_chunks(text)
            store_chunks(chunks, collection_name=COLLECTION_NAME)
            return {"status": "stored", "collection": COLLECTION_NAME, "filename": file.filename}
        except Exception as exc:
            error_message = str(exc)
            # Check for common indicators of rate limiting or capacity issues
            is_rate_limit_error = "Status 429" in error_message or \
                                  "Service tier capacity exceeded" in error_message or \
                                  "Too Many Requests" in error_message

            if is_rate_limit_error:
                if attempt < max_retries - 1:
                    current_delay = initial_retry_delay_seconds * (2 ** attempt)
                    await asyncio.sleep(current_delay)
                    continue
            
            raise HTTPException(
                status_code=500, 
                detail=f"Failed to store document: {exc}"
            )

    raise HTTPException(
        status_code=500, 
        detail="An unexpected error occurred during document storage after all retries."
    )

@router.post("/ask")
async def ask(req: QuestionRequest):
    answer = await asyncio.to_thread(ask_question, req.question)
    return {"answer": answer}
