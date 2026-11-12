from fastapi import APIRouter, UploadFile, File, HTTPException
import tempfile, os
from api.models.schemas import IngestRequest
# from services.ingest_service import IngestService
from core.dependencies import ingest_service

router = APIRouter()

@router.post("/ingest")

async def ingest(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is required.",
        )
    
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported.",
        )
    
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf",) as temp_file:
            content = await file.read()
            temp_file.write(content)
            temp_path = temp_file.name

        result = await ingest_service.ingest_pdf(file_path=temp_path, filename=file.filename)
        return result

    finally:
        if (temp_path and os.path.exists(temp_path)):
            os.remove(temp_path)