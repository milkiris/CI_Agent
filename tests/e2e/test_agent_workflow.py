import uuid
from pathlib import Path

import pytest

from agent.runtime import AgentRuntime
from memory.redis_conversation_store import RedisConversationStore
from agent.context_builder import ContextBuilder

from generation.llm import LLMService

from tools.registry import ToolRegistry
from tools.knowledge import SearchKnowledgeBaseTool
from tools.knowledge import ListDocumentsTool, GetDocumentMetadataTool

from core.config import settings


@pytest.mark.asyncio
async def test_agent_knowledge_workflow(e2e_services):
    """
    Real Agent E2E:

    PDF ingestion
        -> Milvus + BM25
        -> AgentRuntime
        -> LLM tool selection
        -> search_knowledge_base
        -> final answer

    External dependencies:
        - Milvus
        - Redis
        - LLM API
    """

    # =====================================================
    # 1. Prepare test document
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

    assert ingest_result["status"] in {"success", "already_exists"}
    if ingest_result["status"] == "success":
        assert ingest_result["chunks"] > 0

    # =====================================================
    # 2. Build Tool Registry
    # =====================================================

    search_tool = SearchKnowledgeBaseTool(
        search_service=e2e_services.search,
    )

    list_documents_tool = ListDocumentsTool(
        document_repository=e2e_services.repository,
    )

    metadata_tool = GetDocumentMetadataTool(
        document_repository=e2e_services.repository,
    )

    tool_registry = ToolRegistry(
        [
            search_tool,
            list_documents_tool,
            metadata_tool,
        ]
    )

    # =====================================================
    # 3. Build Agent Runtime
    # =====================================================

    from redis.asyncio import Redis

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

    agent = AgentRuntime(
        llm_service=LLMService(),
        tool_registry=tool_registry,
        conversation_store=conversation_store,
        context_builder=context_builder,
        max_iteration=5,
    )

    # =====================================================
    # 4. Execute Agent
    # =====================================================

    conversation_id = f"e2e-agent-{uuid.uuid4().hex}"

    result = await agent.run(
        user_message=(
            "According to the employee policy, "
            "how many days of annual leave do employees receive?"
        ),
        conversation_id=conversation_id,
    )

    # =====================================================
    # 5. Verify Agent Result
    # =====================================================

    print("\n=== AGENT RESULT ===")
    print("Answer:", result.answer)
    print("Error:", result.error)
    print("Total tool calls:", result.total_tool_calls)

    print("\n=== AGENT TRAJECTORY ===")

    for step in result.steps:
        print(
            f"Step {step.step_id}: "
            f"{step.tool_name} "
            f"args={step.arguments} "
            f"error={step.error}"
        )

    assert result.error is None

    assert result.answer

    assert "17" in result.answer

    # =====================================================
    # 6. Verify Tool Selection
    # =====================================================

    actual_tools = [
        step.tool_name
        for step in result.steps
        if step.tool_name
    ]

    assert "search_knowledge_base" in actual_tools

    assert result.total_tool_calls >= 1

    # =====================================================
    # 7. Verify No Tool Execution Errors
    # =====================================================

    search_steps = [
        step
        for step in result.steps
        if step.tool_name == "search_knowledge_base"
    ]

    assert len(search_steps) >= 1

    assert all(
        step.error is None
        for step in search_steps
    )

    # =====================================================
    # 8. Cleanup
    # =====================================================

    await redis_client.aclose()