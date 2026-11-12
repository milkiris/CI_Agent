import json

import pytest

from agent.runtime import AgentRuntime
from core.dependencies import (
    tool_registry,
    context_builder,
)


# =========================================================
# Fake Conversation Store
# =========================================================

class FakeConversationStore:
    def __init__(self):
        self.data = {}

    async def get_messages(self, conversation_id: str):
        return self.data.get(conversation_id, [])

    async def append_message(
        self,
        conversation_id: str,
        message: dict,
    ):
        self.data.setdefault(
            conversation_id,
            []
        ).append(message)

    async def clear(self, conversation_id: str):
        self.data.pop(conversation_id, None)


@pytest.fixture
def conversation_store():
    """
    Fresh in-memory conversation store for every test.

    No Redis connection.
    No event-loop sharing problem.
    """
    return FakeConversationStore()


# =========================================================
# Fake OpenAI-style response objects
# =========================================================

class FakeFunction:
    def __init__(self, name: str, arguments: str):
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
        tool_calls=None,
        content=None,
    ):
        self.tool_calls = tool_calls
        self.content = content

    def model_dump(self, exclude_none=False):
        data = {
            "role": "assistant",
            "content": self.content,
        }

        if self.tool_calls is not None:
            data["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.function.name,
                        "arguments": call.function.arguments,
                    },
                }
                for call in self.tool_calls
            ]

        if exclude_none:
            data = {
                key: value
                for key, value in data.items()
                if value is not None
            }

        return data


# =========================================================
# Fake LLM 1:
# Always requests exactly the same tool + arguments
# =========================================================

class RepeatingToolLLM:
    def __init__(self):
        self.counter = 0

    async def chat_with_tools(self, messages, tools):
        self.counter += 1

        return FakeMessage(
            tool_calls=[
                FakeToolCall(
                    call_id=f"call_{self.counter}",
                    name="search_knowledge_base",
                    arguments=json.dumps({
                        "query": "annual leave",
                        "top_k": 5,
                    }),
                )
            ]
        )


# =========================================================
# Fake LLM 2:
# Always calls search, but with different arguments
# =========================================================

class EndlessToolLLM:
    def __init__(self):
        self.counter = 0

    async def chat_with_tools(self, messages, tools):
        self.counter += 1

        return FakeMessage(
            tool_calls=[
                FakeToolCall(
                    call_id=f"call_{self.counter}",
                    name="search_knowledge_base",
                    arguments=json.dumps({
                        "query": f"annual leave {self.counter}",
                        "top_k": 5,
                    }),
                )
            ]
        )


# =========================================================
# Fake LLM 3:
# Always requests a nonexistent tool
# =========================================================

class UnknownToolLLM:
    def __init__(self):
        self.counter = 0

    async def chat_with_tools(self, messages, tools):
        self.counter += 1

        return FakeMessage(
            tool_calls=[
                FakeToolCall(
                    call_id=f"fake_call_{self.counter}",
                    name="totally_fake_tool",
                    arguments="{}",
                )
            ]
        )


# =========================================================
# TEST 1: Duplicate tool call
# =========================================================

@pytest.mark.asyncio
async def test_duplicate_tool_call_is_blocked(
    conversation_store,
):
    conversation_id = "test-duplicate-tool"

    runtime = AgentRuntime(
        llm_service=RepeatingToolLLM(),
        tool_registry=tool_registry,
        conversation_store=conversation_store,
        context_builder=context_builder,
        max_iteration=5,
        max_tool_calls=5,
    )

    result = await runtime.run(
        conversation_id=conversation_id,
        user_message=(
            "How many annual leave days "
            "do employees get?"
        ),
    )

    assert result.error == "duplicate_tool_call"

    # First call executes.
    # Second identical call is blocked before invoke().
    assert result.total_tool_calls == 1

    assert len(result.steps) == 1

    assert (
        result.steps[0].tool_name
        == "search_knowledge_base"
    )


# =========================================================
# TEST 2: MAX_AGENT_STEPS
# =========================================================

@pytest.mark.asyncio
async def test_agent_stops_at_max_steps(
    conversation_store,
):
    conversation_id = "test-max-agent-steps"

    runtime = AgentRuntime(
        llm_service=EndlessToolLLM(),
        tool_registry=tool_registry,
        conversation_store=conversation_store,
        context_builder=context_builder,

        max_iteration=3,

        # Keep this higher than max_iteration,
        # otherwise max_tool_calls could trigger first.
        max_tool_calls=10,
    )

    result = await runtime.run(
        conversation_id=conversation_id,
        user_message="Keep searching.",
    )

    assert (
        result.error
        == "max_agent_steps_exceeded"
    )

    assert result.total_tool_calls == 3

    assert len(result.steps) == 3

    assert all(
        step.tool_name == "search_knowledge_base"
        for step in result.steps
    )


# =========================================================
# TEST 3: Unknown tool
# =========================================================

@pytest.mark.asyncio
async def test_unknown_tool_does_not_crash(
    conversation_store,
):
    conversation_id = "test-unknown-tool"

    runtime = AgentRuntime(
        llm_service=UnknownToolLLM(),
        tool_registry=tool_registry,
        conversation_store=conversation_store,
        context_builder=context_builder,
        max_iteration=2,
        max_tool_calls=5,
    )

    result = await runtime.run(
        conversation_id=conversation_id,
        user_message="Do something.",
    )

    # Runtime did not crash
    assert result is not None

    # Unknown tool is recorded in trajectory
    assert any(
        step.error == "unknown_tool"
        for step in result.steps
    )

    # Registry rejected it before invoke(),
    # therefore no actual tool execution happened.
    assert result.total_tool_calls == 0

    # Fake LLM keeps requesting the unknown tool,
    # so eventually MAX_AGENT_STEPS stops the run.
    assert (
        result.error
        == "max_agent_steps_exceeded"
    )
    

# =========================================================
# Fake LLM 4:
# Sends invalid arguments to a valid tool
# =========================================================

class InvalidArgsLLM:
    def __init__(self):
        self.counter = 0

    async def chat_with_tools(self, messages, tools):
        self.counter += 1

        return FakeMessage(
            tool_calls=[
                FakeToolCall(
                    call_id=f"invalid_args_{self.counter}",
                    name="search_knowledge_base",
                    arguments=json.dumps({
                        "query": "annual leave",

                        # SearchKnowledgeBaseArgs:
                        # top_k must be <= 10
                        "top_k": 999,
                    }),
                )
            ]
        )


# =========================================================
# TEST 4: Invalid tool arguments
# =========================================================

@pytest.mark.asyncio
async def test_invalid_tool_arguments_do_not_crash(
    conversation_store,
):
    conversation_id = "test-invalid-tool-arguments"

    runtime = AgentRuntime(
        llm_service=InvalidArgsLLM(),

        # Real tool layer
        tool_registry=tool_registry,

        # Fake memory
        conversation_store=conversation_store,

        # Real context builder
        context_builder=context_builder,

        max_iteration=2,
        max_tool_calls=5,
    )

    result = await runtime.run(
        conversation_id=conversation_id,
        user_message="Search annual leave.",
    )

    # 1. Runtime itself should not crash
    assert result is not None

    # 2. Invalid tool call should appear in trajectory
    assert len(result.steps) > 0

    # 3. At least one step should contain a controlled error
    assert any(
        step.error is not None
        for step in result.steps
    )