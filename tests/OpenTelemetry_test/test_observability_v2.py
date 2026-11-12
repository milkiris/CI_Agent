import pytest

from observability.tracing import setup_tracing
from core.dependencies import tool_registry
from tools.base import ToolError

from unittest.mock import AsyncMock, MagicMock, patch
from openai import APITimeoutError
from generation.llm import LLMService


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
    

@pytest.mark.asyncio
async def test_tool_validation_failure(span_exporter):

    tool = tool_registry.get(
        "search_knowledge_base"
    )

    result = await tool.invoke({
        "query": "annual leave",
        "top_k": 999,
    })

    # ==========================================
    # Functional Assertions
    # ==========================================

    assert isinstance(result, ToolError)

    assert result.error_type == "validation_error"

    # ==========================================
    # Observability Assertions
    # ==========================================

    spans = span_exporter.get_finished_spans()

    assert len(spans) > 0

    for span in spans:
        print(
            span.name,
            span.attributes,
            span.events,
            span.status.status_code,
        )
    

    tool_spans = [
        span
        for span in spans
        if span.name == "tool.invoke"
    ]
    
    assert len(tool_spans) == 1

    tool_span = tool_spans[0]

    assert tool_span.attributes["tool.name"] == "search_knowledge_base"

    assert tool_span.attributes["tool.success"] is False

    assert tool_span.attributes["tool.error_type"] == "validation_error"

    assert tool_span.status.status_code == StatusCode.ERROR
        


@pytest.mark.asyncio
async def test_llm_retry_then_success(span_exporter):

    # =====================================================
    # 1. Initialize OpenTelemetry
    # =====================================================

    setup_tracing()

    # =====================================================
    # 2. Create real LLMService
    # =====================================================

    llm_service = LLMService()

    # =====================================================
    # 3. Mock successful response
    # =====================================================

    successful_message = MagicMock()
    successful_message.content = "Success"
    successful_message.tool_calls = None

    successful_response = MagicMock()

    successful_response.choices = [
        MagicMock(
            message=successful_message,
            finish_reason="stop",
        )
    ]

    # Optional: mock token usage
    successful_response.usage.prompt_tokens = 10
    successful_response.usage.completion_tokens = 5
    successful_response.usage.total_tokens = 15

    # =====================================================
    # 4. Inject timeout on first request
    # =====================================================

    timeout_error = APITimeoutError(
        request=MagicMock()
    )

    mock_create = AsyncMock(
        side_effect=[
            timeout_error,
            successful_response,
        ]
    )

    llm_service.client.chat.completions.create = mock_create

    # =====================================================
    # 5. Execute with mocked backoff
    # =====================================================

    with patch(
        "generation.llm.asyncio.sleep",
        new_callable=AsyncMock,
    ) as mock_sleep:

        result = await llm_service.chat_with_tools(
            messages=[
                {
                    "role": "user",
                    "content": "Hello",
                }
            ],
            tools=[],
        )

    # =====================================================
    # 6. Assertions
    # =====================================================

    # First request failed, second succeeded
    assert mock_create.call_count == 2

    # Retry mechanism invoked backoff
    assert mock_sleep.await_count == 1

    # Final result is successful
    assert result is successful_message

    assert result.content == "Success"

    # ==========================================
    # Observability Assertions
    # ==========================================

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
    

    spans = span_exporter.get_finished_spans()

    llm_spans = [
        span
        for span in spans
        if span.name == "llm.chat_with_tools"
    ]

    assert len(llm_spans) == 1

    llm_span = llm_spans[0]

    assert llm_span.attributes["llm.attempts"] == 2

    assert llm_span.attributes["llm.retry_count"] == 1

    assert llm_span.attributes["llm.total_tokens"] == 15

    assert llm_span.status.status_code in (
        StatusCode.UNSET,
        StatusCode.OK,
    )

    retry_events = [
        event
        for event in llm_span.events
        if event.name == "llm.retry"
    ]

    assert len(retry_events) == 1
