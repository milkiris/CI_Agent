import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from baselines.rule_based import RuleBaseline
from baselines.single_shot_llm import SingleShotLLMBaseline
from evaluation.agent_adapter import DiagnosisAgentAdapter
from evaluation.context import build_context
from evaluation.schemas import EvaluationConfig
from benchmark.dataset import DEFAULT_ROOT, load_case


@pytest.mark.parametrize('case_id', ['code_001', 'code_002'])
async def test_three_systems_offline(case_id):
    case = load_case(case_id)
    config = EvaluationConfig(repetitions=1)
    calls = []

    class FakeLLM:
        def __init__(self, context):
            self.context = context

        async def generate_json(self, messages):
            calls.append('single')
            assert 'ground_truth' not in messages[-1]['content']
            return dict(run_id=self.context.run_id, status='abstained', abstain_reason='Insufficient evidence')

        async def chat_with_tools(self, messages, tools):
            calls.append('agent')
            assert tools == []
            return SimpleNamespace(content=json.dumps(dict(action='abstain', reason='Insufficient evidence')),
                                   tool_calls=None)

        async def close(self):
            pass

    systems = [RuleBaseline(), SingleShotLLMBaseline(FakeLLM), DiagnosisAgentAdapter(FakeLLM)]
    contexts = []
    for system in systems:
        context = build_context(case, DEFAULT_ROOT, config)
        contexts.append(context)
        report = await system.diagnose(case, context)
        assert report.run_id == context.run_id
        assert report.status == 'abstained'
    assert calls == ['single', 'agent']
    assert contexts[0].store is not contexts[1].store
    assert len({c.prompt for c in contexts}) == 1


async def test_invalid_single_shot_does_not_retry():
    context = build_context(load_case('code_001'), DEFAULT_ROOT, EvaluationConfig())
    calls = []

    class BadLLM:
        def __init__(self, context):
            pass

        async def generate_json(self, messages):
            calls.append('call')
            return {'status': 'invented'}

        async def close(self):
            calls.append('close')

    with pytest.raises(ValueError):
        await SingleShotLLMBaseline(BadLLM).diagnose(load_case('code_001'), context)
    assert calls == ['call', 'close']


async def test_rule_is_deterministic():
    case = load_case('code_001')
    baseline = RuleBaseline()
    reports = [await baseline.diagnose(case, build_context(case, DEFAULT_ROOT, EvaluationConfig())) for _ in range(2)]
    assert reports[0] == reports[1]


@pytest.mark.parametrize('case_id,marker', [
    ('dep_001', "ModuleNotFoundError: No module named 'requests'"),
    ('dep_002', 'ResolutionImpossible'),
])
async def test_dependency_errors_visible_and_cited(case_id, marker):
    case = load_case(case_id)
    config = EvaluationConfig()
    context = build_context(case, DEFAULT_ROOT, config)
    assert marker in context.prompt
    assert len(context.prompt) <= config.max_input_chars
    report = await RuleBaseline().diagnose(case, context)
    assert report.status == 'diagnosed'
    assert report.root_cause_category == 'dependency_failure'
    for eid in report.evidence_ids:
        assert context.store.get(eid).source_type == 'job_log'
        assert eid in context.prompt
        assert marker in context.visible_log_text[eid]


async def test_rule_cannot_read_hidden_log_content():
    case = load_case('dep_002')
    context = build_context(case, DEFAULT_ROOT, EvaluationConfig())
    context.visible_log_text = {eid: 'ordinary output' for eid in context.visible_log_text}
    report = await RuleBaseline().diagnose(case, context)
    assert report.status == 'abstained'


async def test_context_contains_and_registers_actual_diff():
    case = load_case('code_002')
    context = build_context(case, DEFAULT_ROOT, EvaluationConfig())
    diff = context.investigation.failure_context.commit_diff
    assert diff is not None
    assert diff.files
    assert diff.files[0].filename in context.prompt
    record = next(r for r in context.store.list_all() if r.source_type == 'git_diff')
    assert record.evidence_id in context.prompt
    assert record.content in context.prompt
    assert len(context.prompt) <= context.config.max_input_chars


async def test_single_shot_prompt_documents_report_constraints():
    context = build_context(load_case('code_001'), DEFAULT_ROOT, EvaluationConfig())
    captured = {}

    class FakeLLM:
        def __init__(self, _): pass
        async def generate_json(self, messages):
            captured['system'] = messages[0]['content']
            return {'run_id': context.run_id, 'status': 'abstained', 'abstain_reason': 'Not enough evidence'}
        async def close(self): pass

    report = await SingleShotLLMBaseline(FakeLLM).diagnose(load_case('code_001'), context)
    assert report.status == 'abstained'
    assert 'claims empty' in captured['system']
    assert 'List only evidence IDs shown in the context' in captured['system']
    assert 'Do not copy inferred facts into structured claims' in captured['system']
    assert context.trace['evidence_validation']['valid']


async def test_single_shot_validates_report_with_only_visible_evidence_ids():
    case = load_case('dep_001')
    context = build_context(case, DEFAULT_ROOT, EvaluationConfig())
    evidence_id = next(r.evidence_id for r in context.store.list_all() if r.source_type == 'job_log')

    class ValidLLM:
        def __init__(self, _): pass
        async def generate_json(self, messages):
            system = messages[0]['content']
            assert 'Leave claims as an empty list' in system
            assert evidence_id in messages[1]['content']
            return {'run_id': context.run_id, 'status': 'diagnosed',
                'root_cause_category': 'dependency_failure',
                'root_cause': 'The install or collection log reports a missing dependency.',
                'evidence_ids': [evidence_id], 'claims': [], 'confidence': 'medium'}
        async def close(self): pass

    report = await SingleShotLLMBaseline(ValidLLM).diagnose(case, context)
    assert report.status == 'diagnosed'
    assert report.evidence_ids == [evidence_id]
    assert context.trace['evidence_validation']['valid'] is True


async def test_single_shot_rejects_unknown_evidence_id_with_detail():
    case = load_case('dep_001')
    context = build_context(case, DEFAULT_ROOT, EvaluationConfig())

    class HallucinatingLLM:
        def __init__(self, _): pass
        async def generate_json(self, messages):
            return {'run_id': context.run_id, 'status': 'diagnosed',
                'root_cause_category': 'dependency_failure', 'root_cause': 'Cause',
                'evidence_ids': ['ev_not_in_context'], 'claims': []}
        async def close(self): pass

    with pytest.raises(ValueError, match='Unknown evidence IDs'):
        await SingleShotLLMBaseline(HallucinatingLLM).diagnose(case, context)
    assert 'ev_not_in_context' in context.trace['validation_errors'][0]


async def test_agentic_adapter_executes_registered_fixture_tool():
    case = load_case('unknown_001')
    context = build_context(case, DEFAULT_ROOT,
        EvaluationConfig(protocol='agentic_investigation', max_steps=3, max_tool_calls=2))
    seen_tools = []

    class ToolMessage:
        content = None

        def __init__(self):
            self.tool_calls = [SimpleNamespace(
                id='fixture-call-1',
                function=SimpleNamespace(name='get_workflow_run', arguments='{}'),
            )]

        def model_dump(self, **kwargs):
            return {'role': 'assistant', 'tool_calls': [{
                'id': 'fixture-call-1', 'type': 'function',
                'function': {'name': 'get_workflow_run', 'arguments': '{}'},
            }]}

    class ToolRequestingLLM:
        def __init__(self, _):
            self.turn = 0

        async def chat_with_tools(self, messages, tools):
            seen_tools.append({tool['name'] for tool in tools})
            self.turn += 1
            if self.turn == 1:
                return ToolMessage()
            assert any(message.get('role') == 'tool' for message in messages)
            return SimpleNamespace(content=json.dumps({
                'action': 'abstain', 'reason': 'Diagnostic evidence is removed',
            }), tool_calls=None)

        async def close(self):
            pass

    report = await DiagnosisAgentAdapter(ToolRequestingLLM).diagnose(case, context)
    assert report.status == 'abstained'
    assert all('get_workflow_run' in names for names in seen_tools)
    assert context.trace['available_tools'] == [
        'get_workflow_run', 'list_workflow_jobs', 'get_job_logs', 'get_commit_diff',
    ]
    assert context.trace['tool_calls'] == 1
    assert context.trace['llm_iterations'] == 2
    assert len(context.trace['tool_steps']) == 1
    assert context.trace['tool_steps'][0]['tool_name'] == 'get_workflow_run'
    assert context.trace['tool_steps'][0]['error'] is None
