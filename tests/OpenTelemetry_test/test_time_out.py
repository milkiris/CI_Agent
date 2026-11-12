import asyncio
from types import SimpleNamespace

import pytest
from pydantic import BaseModel
from opentelemetry import trace

from tools.base import BaseTool
from tools.registry import ToolRegistry
from agent.runtime import AgentRuntime

from observability.tracing import setup_tracing


from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.trace import StatusCode

# ============================================================
# Initialize tracing once
# ============================================================

@pytest.fixture(scope="module")
def tracing_provider():

    provider = trace.get_tracer_provider()

    if not isinstance(provider, TracerProvider):
        provider = setup_tracing()

    return provider


# ============================================================
# Attach memory exporter once
# ============================================================

@pytest.fixture(scope="module")
def memory_exporter(tracing_provider):

    exporter = InMemorySpanExporter()

    processor = SimpleSpanProcessor(
        exporter
    )

    tracing_provider.add_span_processor(
        processor
    )

    yield exporter

    tracing_provider.force_flush()


# ============================================================
# Clear spans before each test
# ============================================================

@pytest.fixture
def span_exporter(memory_exporter):

    memory_exporter.clear()

    yield memory_exporter
    
    
# ============================================================
# Fake conversation store
# ============================================================

class FakeConversationStore:

    def __init__(self):
        self.messages = {}

    async def get_messages(self, conversation_id: str):
        return self.messages.get(conversation_id, [])

    async def append_message(
        self,
        conversation_id: str,
        message: dict,
    ):
        self.messages.setdefault(
            conversation_id,
            []
        ).append(message)


# ============================================================
# Fake context builder
# ============================================================

class FakeContextBuilder:

    def build(
        self,
        system_prompt: str,
        history: list,
        current_user_message: str,
    ):
        return [
            {
                "role": "system",
                "content": system_prompt,
            },
            *history,
            {
                "role": "user",
                "content": current_user_message,
            },
        ]

    def truncate_tool_result(self, result):
        # AgentRuntime 最后要求 content 是 string
        import json

        if isinstance(result, str):
            return result

        return json.dumps(
            result,
            ensure_ascii=False,
        )


# ============================================================
# Slow Tool
# ============================================================

class SlowArgs(BaseModel):
    seconds: float


class SlowResult(BaseModel):
    message: str


class SlowTool(BaseTool):

    name = "slow_tool"

    description = (
        "A tool used to test timeout handling."
    )

    args_schema = SlowArgs
    result_schema = SlowResult

    async def execute(
        self,
        args: SlowArgs,
    ):
        await asyncio.sleep(
            args.seconds
        )

        return SlowResult(
            message="finished"
        )


# ============================================================
# Fake LLM
# ============================================================

class TimeoutTestLLM:

    def __init__(self):
        self.calls = 0

    async def chat_with_tools(
        self,
        messages,
        tools,
    ):
        self.calls += 1

        # First call:
        # ask AgentRuntime to execute slow_tool
        if self.calls == 1:

            function = SimpleNamespace(
                name="slow_tool",
                arguments='{"seconds": 5}',
            )

            tool_call = SimpleNamespace(
                id="slow_call_1",
                function=function,
            )

            message = SimpleNamespace(
                content=None,
                tool_calls=[tool_call],
            )

            # AgentRuntime calls:
            #
            # response_message.model_dump(
            #     exclude_none=True
            # )
            #
            # so our fake needs this method.
            message.model_dump = lambda **kwargs: {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "slow_call_1",
                        "type": "function",
                        "function": {
                            "name": "slow_tool",
                            "arguments":
                                '{"seconds": 5}',
                        },
                    }
                ],
            }

            return message

        # Second call:
        # Agent receives the timeout observation
        # and produces a final answer.
        return SimpleNamespace(
            content=(
                "The tool timed out, so I could "
                "not complete the operation."
            ),
            tool_calls=None,
        )


# ============================================================
# Test
# ============================================================
import pytest

from opentelemetry.trace import StatusCode


@pytest.mark.asyncio
async def test_agent_tool_timeout(
    monkeypatch,
    span_exporter,
):

    # ========================================================
    # 1. Configure timeout
    # ========================================================

    # Avoid waiting for the production timeout.
    monkeypatch.setattr(
        "agent.runtime.TOOL_TIMEOUT_SECONDS",
        0.05,
    )

    # ========================================================
    # 2. Tool registry
    # ========================================================

    registry = ToolRegistry([SlowTool()])

    # ========================================================
    # 3. Agent dependencies
    # ========================================================

    conversation_store = FakeConversationStore()
    context_builder = FakeContextBuilder()
    llm = TimeoutTestLLM()

    # ========================================================
    # 4. Create AgentRuntime
    # ========================================================

    runtime = AgentRuntime(
        llm_service=llm,
        tool_registry=registry,
        conversation_store=conversation_store,
        context_builder=context_builder,
        max_iteration=3,
        max_tool_calls=3,
    )

    # ========================================================
    # 5. Execute
    # ========================================================

    result = await runtime.run(
        conversation_id="obs-timeout-001",
        user_message="Run the slow tool.",
    )
        
    


    # ========================================================
    # 6. Functional Assertions
    # ========================================================

    assert llm.calls == 2

    assert result.total_tool_calls == 1

    assert len(result.steps) == 1

    step = result.steps[0]

    assert step.tool_name == "slow_tool"

    # Runtime recognizes timeout
    assert step.error == "tool_timeout"

    assert step.observation["error_type"] == "tool_timeout"

    # Agent successfully recovered
    assert result.error is None

    assert "timed out" in result.answer.lower()


    # ========================================================
    # 7. Observability Assertions
    # ========================================================

    spans = span_exporter.get_finished_spans()

    assert len(spans) > 0

    for span in spans:
        print(
            "Span:",
            span.name,
            span.attributes,
            [event.name for event in span.events],
            span.status.status_code,
        )


    # ========================================================
    # 8. Tool Span Assertions
    # ========================================================

    tool_spans = [
        span
        for span in spans
        if span.name == "tool.invoke"
    ]

    assert len(tool_spans) == 1

    tool_span = tool_spans[0]

    assert tool_span.attributes["tool.name"] == "slow_tool"

    assert tool_span.attributes["tool.success"] is False

    # Tool task was cancelled by asyncio.wait_for
    assert tool_span.attributes["tool.error_type"] == "cancelled"

    assert tool_span.status.status_code == StatusCode.ERROR


    # ========================================================
    # 9. Agent Span Assertions
    # ========================================================

    agent_spans = [
        span
        for span in spans
        if span.name == "agent.run"
    ]

    assert len(agent_spans) == 1

    agent_span = agent_spans[0]

    assert agent_span.attributes["agent.steps"] == 1

    assert agent_span.attributes["agent.tool_calls"] == 1

    # Agent recovered, so the overall span is not an error.
    assert agent_span.status.status_code in (
        StatusCode.UNSET,
        StatusCode.OK,
    )


    # ========================================================
    # 10. Timeout Event Assertions
    # ========================================================

    timeout_events = [
        event
        for event in agent_span.events
        if event.name == "agent.tool_timeout"
    ]

    assert len(timeout_events) == 1