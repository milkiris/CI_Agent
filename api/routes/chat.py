from fastapi import APIRouter
from api.models.schemas import ChatRequest
from core.dependencies import chat_service
from observability.metrics import Timer
import uuid
# from uuid import UUID
from core.dependencies import agent_runtime

router = APIRouter()

@router.post("/chat")

async def chat(request: ChatRequest):
    return await chat_service.chat(request.message)

@router.post("/agent/chat")
async def agent_chat(
    request: ChatRequest
):
    return await agent_runtime.run(
        conversation_id=request.conversation_id,
        user_message =request.message
    )