# tests/test_tools.py

import pytest

from tools.base import ToolError
from tools.knowledge import (
    SearchKnowledgeBaseTool,
    ListDocumentsTool,
    GetDocumentMetadataTool,
)
from tools.registry import ToolRegistry

from core.dependencies import (
    search_service,
    repository,
)


@pytest.fixture
def search_tool():
    return SearchKnowledgeBaseTool(
        search_service=search_service
    )


@pytest.fixture
def tool_registry():
    search_tool = SearchKnowledgeBaseTool(
        search_service=search_service
    )

    list_documents_tool = ListDocumentsTool(
        document_repository=repository
    )

    metadata_tool = GetDocumentMetadataTool(
        document_repository=repository
    )

    return ToolRegistry(
        tools=[
            search_tool,
            list_documents_tool,
            metadata_tool,
        ]
    )


@pytest.mark.asyncio
async def test_search_tool_rejects_invalid_top_k(search_tool):
    result = await search_tool.invoke({
        "query": "annual leave",
        "top_k": 100,
    })

    assert isinstance(result, ToolError)
    assert result.error_type == "validation_error"


@pytest.mark.asyncio
async def test_search_tool_rejects_empty_query(search_tool):
    result = await search_tool.invoke({
        "query": "",
        "top_k": 5,
    })

    assert isinstance(result, ToolError)
    assert result.error_type == "validation_error"


def test_registry_contains_three_tools(tool_registry):
    tools = tool_registry.list_tools()

    names = {tool.name for tool in tools}

    assert names == {
        "search_knowledge_base",
        "list_documents",
        "get_document_metadata",
    }


@pytest.mark.asyncio
async def test_unknown_tool(tool_registry):
    result = await tool_registry.invoke(
        tool_name="delete_everything",
        arguments={},
    )

    assert result["error_type"] == "tool_not_found"