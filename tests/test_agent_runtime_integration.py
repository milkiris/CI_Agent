import pytest
import pytest_asyncio

from agent.runtime import AgentRuntime
from tools.registry import ToolRegistry
from tools.knowledge import (
    SearchKnowledgeBaseTool,
    ListDocumentsTool,
    GetDocumentMetadataTool,
)
from core.dependencies import (
    llm_service,
    search_service,
    repository,
    ingest_service,
)


@pytest.fixture
def real_registry():

    search_tool = SearchKnowledgeBaseTool(
        search_service=search_service
    )

    list_documents_tool = ListDocumentsTool(
        document_repository=repository
    )

    metadata_tool = GetDocumentMetadataTool(
        document_repository=repository
    )

    return ToolRegistry([
        search_tool,
        list_documents_tool,
        metadata_tool,
    ])


@pytest.fixture
def real_runtime(real_registry):
    return AgentRuntime(
        llm_service=llm_service,
        tool_registry=real_registry,
    )


@pytest_asyncio.fixture
async def seeded_knowledge_base():

    await ingest_service.ingest_pdf(
        "tests/fixtures/test_employee_handbook.pdf"
    )


@pytest.mark.asyncio
async def test_real_agent_knowledge_query(
    real_runtime,
    seeded_knowledge_base,
):
    result = await real_runtime.run(
        "How many days of annual leave do employees get?"
    )

    assert result.total_tool_calls >= 1

    tool_names = [
        step.tool_name
        for step in result.steps
    ]

    assert "search_knowledge_base" in tool_names

    assert "20" in result.answer


@pytest.mark.asyncio
async def test_real_agent_list_documents(
    real_runtime,
    seeded_knowledge_base,
):
    result = await real_runtime.run(
        "What documents are available?"
    )

    assert result.total_tool_calls >= 1

    tool_names = [
        step.tool_name
        for step in result.steps
    ]

    assert "list_documents" in tool_names


@pytest.mark.asyncio
async def test_real_agent_no_tool(
    real_runtime,
):
    result = await real_runtime.run(
        "Hello!"
    )

    assert result.total_tool_calls == 0
    assert result.steps == []


@pytest.mark.asyncio
async def test_real_agent_multi_step(
    real_runtime,
    seeded_knowledge_base,
):
    result = await real_runtime.run(
        "Show me metadata about the document "
        "containing the annual leave policy."
    )

    assert result.total_tool_calls >= 2

    tool_names = [
        step.tool_name
        for step in result.steps
    ]

    assert "search_knowledge_base" in tool_names

    assert "get_document_metadata" in tool_names