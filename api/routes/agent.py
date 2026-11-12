# api/routes/agent.py

from fastapi import APIRouter

from api.models.schemas import AgentRequest
from core.dependencies import agent_runtime

router = APIRouter()

@router.post("/agent")
async def agent(request: AgentRequest):

    return await agent_runtime.run(
        conversation_id=request.conversation_id,
        user_message=request.message,
    )