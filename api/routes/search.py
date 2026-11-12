from fastapi import APIRouter
from api.models.schemas import SearchRequest
from services.search_service import SearchService
from core import dependencies

router = APIRouter()
search_service = dependencies.search_service

@router.post("/search")

async def search(request: SearchRequest):
    answer = search_service.chat(request.query)
    return {"answer": answer}