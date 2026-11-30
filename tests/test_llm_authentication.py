import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
from openai import AuthenticationError

from agents.context_builder import ContextBuilder
from core.agent_runtime import AgentRuntime
from generation.llm import LLMService
from memory.conversation_store import ConversationStore
from tools.registry import ToolRegistry


def test_authentication_failure_has_safe_code_and_preserves_iteration():
    request = httpx.Request('POST', 'https://example.test')
    error = AuthenticationError('private credential detail', response=httpx.Response(401, request=request), body=None)
    create = AsyncMock(side_effect=error)
    service = LLMService.__new__(LLMService)
    service.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    service.model = 'test'
    service._backoff = AsyncMock()
    runtime = AgentRuntime(service, ToolRegistry([]), ConversationStore(), ContextBuilder())
    result = asyncio.run(runtime.run('auth-test', 'diagnose'))
    assert result.error == 'llm_authentication_error'
    assert result.total_llm_iterations == 1
    assert result.total_tool_calls == 0
    assert 'private credential detail' not in result.answer
    create.assert_awaited_once()
    service._backoff.assert_not_awaited()
