import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from generation.llm import LLMService


@pytest.mark.asyncio
async def test_llm_retries_after_timeout():
    """
    First LLM request times out.
    Second request succeeds.

    Expected:
    - LLM retries once
    - create() is called twice
    - successful message is returned
    """

    llm_service = LLMService()

    successful_message = MagicMock()
    successful_message.content = "Success"
    successful_message.tool_calls = None

    successful_response = MagicMock()
    successful_response.choices = [
        MagicMock(message=successful_message)
    ]

    # Replace this import path if your llm.py imports
    # APITimeoutError differently.
    from openai import APITimeoutError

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

    # Avoid actually sleeping during retry/backoff.
    with patch(
        "generation.llm.asyncio.sleep",
        new_callable=AsyncMock,
    ):
        result = await llm_service.chat_with_tools(
            messages=[
                {
                    "role": "user",
                    "content": "Hello",
                }
            ],
            tools=[],
        )

    assert mock_create.call_count == 2
    assert result is successful_message
    assert result.content == "Success"