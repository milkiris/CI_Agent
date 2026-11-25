from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from openai import APITimeoutError, RateLimitError, APIStatusError, BadRequestError

from errors.llm import LLMTimeoutError, LLMUnavailableError
from generation.llm import LLMService


@pytest.mark.asyncio
@pytest.mark.parametrize("kind,expected", [
    ("timeout", LLMTimeoutError),
    ("rate_limit", LLMUnavailableError),
    ("server", LLMUnavailableError),
    ("bad_request", BadRequestError),
])
async def test_llm_error_conversion_and_retry_policy(monkeypatch, kind, expected):
    monkeypatch.setattr("generation.llm.LLM_MAX_ATTEMPTS", 2)
    request = httpx.Request("POST", "https://llm.example.test")
    if kind == "timeout":
        error = APITimeoutError(request=request)
    else:
        cls, status = {
            "rate_limit": (RateLimitError, 429),
            "server": (APIStatusError, 503),
            "bad_request": (BadRequestError, 400),
        }[kind]
        error = cls("failure", response=httpx.Response(status, request=request), body=None)
    create = AsyncMock(side_effect=error)
    service = LLMService.__new__(LLMService)
    service.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    service.model = "test"
    service._backoff = AsyncMock()
    with pytest.raises(expected) as caught:
        await service.chat_with_tools([], [])
    assert create.await_count == (1 if kind == "bad_request" else 2)
    assert service._backoff.await_count == (0 if kind == "bad_request" else 1)
    if kind != "bad_request":
        assert caught.value.__cause__ is error
