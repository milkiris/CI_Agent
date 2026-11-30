import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from test_diagnosis_e2e import setup_pipeline
from services.diagnosis_service import diagnose_report
from scripts.diagnosis_run import save_execution
from models.diagnosis_trace import DiagnosisTrace


@pytest.mark.parametrize('crash', [False, True])
def test_tool_trace_survives_report_and_disk(tmp_path, crash):
    agent, context = setup_pipeline({'action': 'abstain'})
    call = SimpleNamespace(
        tool_calls=[SimpleNamespace(id='1', function=SimpleNamespace(name='missing_tool', arguments='{}'))],
        model_dump=lambda **kw: {'role': 'assistant', 'content': ''},
    )
    finish = RuntimeError('private detail') if crash else SimpleNamespace(tool_calls=None, content='{"action":"abstain","reason":"No evidence"}')
    agent.runtime.llm_service.chat_with_tools = AsyncMock(side_effect=[call, finish])
    execution = asyncio.run(diagnose_report(agent, context, conversation_id='trace'))
    assert execution.trace.steps == 1
    assert execution.trace.llm_iterations == 2
    step = execution.trace.tool_steps[0]
    assert step.tool_name == 'missing_tool'
    assert step.arguments == {}
    assert step.error == 'tool_not_found'
    assert step.observation['error_type'] == step.error
    assert step.latency_ms == 0
    if crash:
        assert execution.report.status == 'failed'
        assert execution.trace.stop_reason == 'runtime_exception'
    save_execution(execution, str(tmp_path))
    saved = next(tmp_path.rglob('diagnosis_trace.json'))
    assert DiagnosisTrace.model_validate_json(saved.read_text()) == execution.trace


def test_old_trace_is_readable():
    assert DiagnosisTrace(run_id=1, steps=2).tool_steps == []
