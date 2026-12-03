"""Exercise the runtime without an async pytest plugin or model service."""
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from core.agent_runtime import AgentRuntime
from agents.context_builder import ContextBuilder
from memory.conversation_store import ConversationStore
from tools.registry import ToolRegistry
from models.diagnosis import parse_final_decision


@pytest.mark.parametrize('action,args', [
    ('final', {'root_cause':'test', 'root_cause_category':'environment_failure', 'evidence_ids':['missing']}),
    ('abstain', {'reason':'missing logs'}),
])
def test_terminal_function_envelope(action, args):
    llm = Mock()
    llm.chat_with_tools = AsyncMock(return_value=SimpleNamespace(content=None, tool_calls=[SimpleNamespace(function=SimpleNamespace(name=action, arguments=json.dumps(args)))]))
    runtime = AgentRuntime(llm, ToolRegistry([]), ConversationStore(), ContextBuilder())
    runtime.terminal_action_names = frozenset({'final','abstain'})
    result = asyncio.run(runtime.run('terminal-test', 'diagnose'))
    assert result.error is None
    assert result.total_tool_calls == 0
    assert result.steps == []
    decision = parse_final_decision(result.answer)
    assert decision.action == action
    if action == 'final':
        # Do not silently drop unsupported IDs; downstream validation owns them.
        assert decision.evidence_ids == ['missing']
    assert llm.chat_with_tools.await_count == 1


@pytest.mark.parametrize('arguments', ['{', '[]', '{"action":"abstain"}'])
def test_malformed_terminal_fails_final_parser(arguments):
    llm = Mock()
    llm.chat_with_tools = AsyncMock(return_value=SimpleNamespace(content=None, tool_calls=[SimpleNamespace(function=SimpleNamespace(name='final', arguments=arguments))]))
    runtime = AgentRuntime(llm, ToolRegistry([]), ConversationStore(), ContextBuilder())
    runtime.terminal_action_names = frozenset({'final','abstain'})
    result = asyncio.run(runtime.run('bad-terminal', 'diagnose'))
    assert not result.steps
    with pytest.raises(ValueError):
        parse_final_decision(result.answer)
