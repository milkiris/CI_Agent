import pytest

from agent.runtime import AgentRuntime
from tools.knowledge import (
    SearchKnowledgeBaseTool,
    GetDocumentMetadataTool,
    ListDocumentsTool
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
def metadata_tool():
    return GetDocumentMetadataTool(
        document_repository=repository
    )

@pytest.fixture
def list_documents_tool():
    return ListDocumentsTool(
        document_repository=repository
    )


class FakeFunction:

    def __init__(
        self,
        name: str,
        arguments: str,
    ):
        self.name = name
        self.arguments = arguments


class FakeToolCall:

    def __init__(
        self,
        call_id: str,
        name: str,
        arguments: str,
    ):
        self.id = call_id
        self.function = FakeFunction(
            name=name,
            arguments=arguments,
        )


class FakeMessage:

    def __init__(
        self,
        content=None,
        tool_calls=None,
    ):
        self.content = content
        self.tool_calls = tool_calls

    def model_dump(self, exclude_none=True):

        data = {
            "role": "assistant",
        }

        if self.content is not None:
            data["content"] = self.content

        if self.tool_calls is not None:
            data["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.function.name,
                        "arguments":
                            call.function.arguments,
                    },
                }
                for call in self.tool_calls
            ]

        return data


class FakeLLMService:

    def __init__(self, responses):
        self.responses = responses
        self.index = 0

    async def chat_with_tools(
        self,
        messages,
        tools,
    ):

        response = self.responses[self.index]

        self.index += 1

        return response


@pytest.mark.asyncio
async def test_agent_single_tool(
    search_tool,
):

    fake_llm = FakeLLMService([
        FakeMessage(
            tool_calls=[
                FakeToolCall(
                    call_id="call_1",
                    name="search_knowledge_base",
                    arguments=(
                        '{"query": "annual leave", '
                        '"top_k": 5}'
                    ),
                )
            ]
        ),
        FakeMessage(
            content=(
                "Employees receive "
                "20 days of annual leave."
            )
        ),
    ])

    registry = ToolRegistry([
        search_tool
    ])

    runtime = AgentRuntime(
        llm_service=fake_llm,
        tool_registry=registry,
    )

    result = await runtime.run(
        "How many days of annual leave "
        "do employees get?"
    )

    assert result.total_tool_calls == 1

    assert len(result.steps) == 1

    assert (
        result.steps[0].tool_name
        == "search_knowledge_base"
    )

    assert "20" in result.answer


@pytest.mark.asyncio
async def test_agent_multi_step(
    search_tool,
    metadata_tool,
):

    fake_llm = FakeLLMService([
        FakeMessage(
            tool_calls=[
                FakeToolCall(
                    call_id="call_1",
                    name="search_knowledge_base",
                    arguments=(
                        '{"query": '
                        '"annual leave policy", '
                        '"top_k": 5}'
                    ),
                )
            ]
        ),

        FakeMessage(
            tool_calls=[
                FakeToolCall(
                    call_id="call_2",
                    name="get_document_metadata",
                    arguments=(
                        '{"document_id": "doc_001"}'
                    ),
                )
            ]
        ),

        FakeMessage(
            content=(
                "The annual leave policy is "
                "contained in employee_handbook.pdf."
            )
        ),
    ])

    registry = ToolRegistry([
        search_tool,
        metadata_tool,
    ])

    runtime = AgentRuntime(
        llm_service=fake_llm,
        tool_registry=registry,
    )

    result = await runtime.run(
        "Show me metadata about the document "
        "containing the annual leave policy."
    )

    assert result.total_tool_calls == 2

    assert len(result.steps) == 2

    assert (
        result.steps[0].tool_name
        == "search_knowledge_base"
    )

    assert (
        result.steps[1].tool_name
        == "get_document_metadata"
    )
    
@pytest.mark.asyncio
async def test_agent_list_documents(
    list_documents_tool,
):

    fake_llm = FakeLLMService([
        FakeMessage(
            tool_calls=[
                FakeToolCall(
                    call_id="call_1",
                    name="list_documents",
                    arguments="{}",
                )
            ]
        ),
        FakeMessage(
            content=(
                "Available documents include "
                "employee_handbook.pdf."
            )
        ),
    ])

    registry = ToolRegistry([
        list_documents_tool
    ])

    runtime = AgentRuntime(
        llm_service=fake_llm,
        tool_registry=registry,
    )

    result = await runtime.run(
        "What documents are available?"
    )

    assert result.total_tool_calls == 1

    assert len(result.steps) == 1

    assert (
        result.steps[0].tool_name
        == "list_documents"
    )
    
@pytest.mark.asyncio
async def test_agent_no_tool():

    fake_llm = FakeLLMService([
        FakeMessage(
            content="Hello! How can I help you?"
        )
    ])

    registry = ToolRegistry([])

    runtime = AgentRuntime(
        llm_service=fake_llm,
        tool_registry=registry,
    )

    result = await runtime.run("Hello!")

    assert result.total_tool_calls == 0

    assert len(result.steps) == 0

    assert result.steps == []

    assert "Hello" in result.answer