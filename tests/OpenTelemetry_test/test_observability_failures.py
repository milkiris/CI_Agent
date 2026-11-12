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

@pytest.mark.asyncio
async def test_tool_validation_failure():

    # pytest 是独立进程，需要自己初始化 tracing
    setup_tracing()

    tool = tool_registry.get(
        "search_knowledge_base"
    )

    result = await tool.invoke({
        "query": "annual leave",
        "top_k": 999,
    })

    print(result)

    assert isinstance(result, ToolError)
    assert result.error_type == "validation_error"

    provider = trace.get_tracer_provider()

    print(
        "TracerProvider:",
        type(provider)
    )

    provider.force_flush()




@pytest.mark.asyncio
async def test_llm_retry_then_success():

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

    # =====================================================
    # 7. Export traces to Phoenix
    # =====================================================

    provider = trace.get_tracer_provider()

    assert provider.force_flush()
