import uuid
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient
from redis.asyncio import Redis

from api.main import app
from api.routes import agent as agent_routes

from agent.runtime import AgentRuntime
from memory.redis_conversation_store import RedisConversationStore
from agent.context_builder import ContextBuilder

from generation.llm import LLMService

from tools.registry import ToolRegistry
from tools.knowledge import SearchKnowledgeBaseTool
from tools.knowledge import (
    ListDocumentsTool,
    GetDocumentMetadataTool,
)

from core.config import settings


@pytest.mark.asyncio
async def test_agent_api_e2e(e2e_services, monkeypatch):
    """
    Real FastAPI E2E:

    HTTP Request
        -> FastAPI Agent Route
        -> AgentRuntime
        -> LLM Tool Selection
        -> SearchKnowledgeBaseTool
        -> Milvus + BM25 + Reranker
        -> LLM Final Answer
        -> HTTP Response

    External dependencies:
        - Milvus
        - Redis
        - LLM API
    """

    # =====================================================
    # 1. Prepare Test Knowledge Base
    # =====================================================

    pdf_path = (
        Path(__file__).parent.parent
        / "fixtures"
        / "e2e_policy.pdf"
    )

    assert pdf_path.exists()

    ingest_result = await e2e_services.ingest.ingest_pdf(
        file_path=str(pdf_path),
        filename="e2e_policy.pdf",
    )

    assert ingest_result["status"] == "success"
    assert ingest_result["chunks"] > 0

    # =====================================================
    # 2. Build Test Tool Registry
    # =====================================================

    tool_registry = ToolRegistry(
        [
            SearchKnowledgeBaseTool(
                search_service=e2e_services.search,
            ),
            ListDocumentsTool(
                document_repository=e2e_services.repository,
            ),
            GetDocumentMetadataTool(
                document_repository=e2e_services.repository,
            ),
        ]
    )

    # =====================================================
    # 3. Build Test AgentRuntime
    # =====================================================

    redis_client = Redis.from_url(
        "redis://localhost:6379",
        decode_responses=True,
    )

    conversation_store = RedisConversationStore(
        redis_client=redis_client,
        ttl_seconds=settings.CONVERSATION_TTL_SECONDS,
        max_stored_messages=settings.MAX_STORED_MESSAGES,
    )

    context_builder = ContextBuilder(
        max_history_messages=settings.MAX_HISTORY_MESSAGES,
        max_tool_result_length=settings.MAX_TOOL_RESULT_LENGTH,
        max_context_tokens=settings.MAX_CONTEXT_TOKENS,
    )

    test_agent_runtime = AgentRuntime(
        llm_service=LLMService(),
        tool_registry=tool_registry,
        conversation_store=conversation_store,
        context_builder=context_builder,
        max_iteration=5,
    )

    # =====================================================
    # 4. Override Route-Level AgentRuntime
    # =====================================================

    monkeypatch.setattr(
        agent_routes,
        "agent_runtime",
        test_agent_runtime,
    )

    # =====================================================
    # 5. Send Real HTTP Request
    # =====================================================

    conversation_id = f"e2e-api-{uuid.uuid4().hex}"

    transport = ASGITransport(app=app)

    try:
        async with AsyncClient(
            transport=transport,
            base_url="http://testserver",
            timeout=120.0,
        ) as client:

            response = await client.post(
                "/agent/agent",
                json={
                    "conversation_id": conversation_id,
                    "message": (
                        "According to the employee policy, "
                        "how many days of annual leave "
                        "do employees receive?"
                    ),
                },
            )

        # =====================================================
        # 6. Verify HTTP Response
        # =====================================================

        print("\n=== API RESPONSE ===")
        print("Status:", response.status_code)
        print("Body:", response.text)

        assert response.status_code == 200, response.text

        data = response.json()

        assert isinstance(data, dict)

        assert "answer" in data
        assert data["answer"]

        assert "17" in data["answer"]

    finally:
        await redis_client.aclose()