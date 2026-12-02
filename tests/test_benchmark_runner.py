from types import SimpleNamespace
import httpx
import pytest
from benchmark.dataset import DEFAULT_ROOT, load_case
from benchmark.benchmark_runner import BenchmarkRunner
from providers.fixture import FixtureCIDataProvider, FixtureScopeError, FixtureMissingError


class FakeLLM:
    model = 'offline-test-model'

    async def chat_with_tools(self, messages, tools):
        return SimpleNamespace(content='{"action":"abstain","reason":"insufficient evidence"}', tool_calls=None)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    async def blocked(*args, **kwargs):
        raise AssertionError('Network must not be used')
    monkeypatch.setattr(httpx.AsyncClient, 'send', blocked)


async def test_provider_isolation_and_copy():
    p = FixtureCIDataProvider(DEFAULT_ROOT / 'cases/code_001/fixtures')
    s = p.source
    first = await p.get_workflow_run(s.owner, s.repo, s.run_id)
    first.head_sha = 'changed'
    assert (await p.get_workflow_run(s.owner, s.repo, s.run_id)).head_sha == s.head_sha
    with pytest.raises(FixtureScopeError):
        await p.get_workflow_run(s.owner, s.repo, 1)
    with pytest.raises(FixtureScopeError):
        await p.list_workflow_jobs(s.owner, s.repo, s.run_id, 999)
    with pytest.raises(FixtureMissingError):
        await p.get_job_logs(s.owner, s.repo, 1)
    with pytest.raises(FixtureScopeError):
        await p.get_commit_diff(s.owner, 'other', s.base_sha, s.head_sha)


async def test_suite_continues_and_repeated_runs_are_fresh(monkeypatch):
    import services.provider_diagnosis as service
    original = service.DiagnosisAgent
    agents = []
    def capture(*args, **kwargs):
        agent = original(*args, **kwargs)
        agents.append(agent)
        return agent
    monkeypatch.setattr(service, 'DiagnosisAgent', capture)
    runner = BenchmarkRunner(llm_factory=FakeLLM)
    results = await runner.run_suite(['code_001', 'missing', 'code_002', 'code_001', 'unknown_001'])
    assert results[1].status == 'failed'
    for i in [0, 2, 3, 4]:
        assert results[i].status == 'abstained'
        assert results[i].trace is not None
        assert results[i].error is None
    assert results[0].prediction == results[3].prediction
    assert results[0].dataset_version == results[3].dataset_version
    assert results[0].dataset_version != results[2].dataset_version
    assert len({r.experiment_id for r in results}) == 5
    assert len({id(a.store) for a in agents}) == 4
    assert len({id(a.runtime) for a in agents}) == 4


async def test_missing_fixture_typed(tmp_path):
    with pytest.raises(FixtureMissingError):
        FixtureCIDataProvider(tmp_path / 'cases/code_001/fixtures')


async def test_bound_case_metadata_mismatch():
    case = load_case('code_001').model_copy(update={'run_attempt': 999})
    result = await BenchmarkRunner(llm_factory=FakeLLM).run_case(case)
    assert result.error == 'ValueError'
    assert result.prediction is None


async def test_context_exposes_exact_comparison_and_final_error():
    seen = []
    class InvalidLLM(FakeLLM):
        async def chat_with_tools(self, messages, tools):
            seen.extend(messages)
            return SimpleNamespace(content='{"action":"final","status":"diagnosed"}', tool_calls=None)
    result = await BenchmarkRunner(llm_factory=InvalidLLM).run_case('code_001')
    case = load_case('code_001')
    text = '\n'.join(m.get('content') or '' for m in seen)
    assert f'Authorized diff base_sha: {case.source.base_sha}' in text
    assert f'Authorized diff head_sha: {case.source.head_sha}' in text
    assert result.status == 'abstained'
    assert result.trace['raw_final_output'] == '{"action":"final","status":"diagnosed"}'
    assert result.trace['final_output_errors'] == ['status: extra_forbidden']


async def test_model_receives_claim_contract():
    import hashlib
    from agents.prompts import DIAGNOSIS_SYSTEM_PROMPT
    seen = []
    class InspectLLM(FakeLLM):
        async def chat_with_tools(self, messages, tools):
            seen.extend(messages)
            return await super().chat_with_tools(messages, tools)
    result = await BenchmarkRunner(llm_factory=InspectLLM).run_case('code_001')
    prompt = seen[0]['content']
    assert prompt.startswith(DIAGNOSIS_SYSTEM_PROMPT)
    assert result.prompt_version == hashlib.sha256(prompt.encode()).hexdigest()
    assert 'Final response JSON Schema:' in prompt
    assert 'exact_line' in prompt and 'same_file' in prompt
    assert 'TOP-LEVEL' in prompt
    assert 'stack_frame and changed_line' in prompt
