"""Report pipeline with real models, store, agent and runtime; only LLM is fake."""
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from agents.context_builder import ContextBuilder
from agents.diagnosis_agent import DiagnosisAgent
from core.agent_runtime import AgentRuntime
from memory.conversation_store import ConversationStore
from models.evidence import InvestigationContext
from models.github import FailureContext, WorkflowRun
from models.evidence_record import EvidenceRecord
from investigation.evidence_store import EvidenceStore
from services.diagnosis_service import diagnose_report
from tools.registry import ToolRegistry


def setup_pipeline(decision, *, error=None, record_run_id=100):
    context = InvestigationContext(
        failure_context=FailureContext(workflow=WorkflowRun(
            id=100, event="push", status="completed", head_sha="abc123"), failed_jobs=[], logs=[]),
        failure_signals=[], evidence_matches=[], unmatched_signal_ids=[], diff_available=False,
    )
    store = EvidenceStore()
    record = store.add(EvidenceRecord.create(
        source_type="evidence_match", source_ref="commit:abc123", run_id=record_run_id,
        head_sha="abc123", content=json.dumps({"file_path": "src/auth.py", "line_number": 85})))
    if decision.get("evidence_ids") == ["real"]:
        decision = {**decision, "evidence_ids": [record.evidence_id], "claims": [
            {"evidence_id": record.evidence_id, "file_path": "src/auth.py", "line_number": 85}]}
    llm = SimpleNamespace(chat_with_tools=AsyncMock(
        return_value=SimpleNamespace(tool_calls=None, content=json.dumps(decision)), side_effect=error))
    builder = ContextBuilder()
    runtime = AgentRuntime(llm, ToolRegistry([]), ConversationStore(), builder)
    agent = DiagnosisAgent(runtime, store, builder)
    return agent, context


@pytest.mark.asyncio
async def test_insufficient_evidence():
    agent, context = setup_pipeline({"action": "abstain", "reason": "Insufficient historical evidence"})
    result = await diagnose_report(agent, context, conversation_id="test")
    assert result.report.status == "abstained"
    assert result.report.root_cause is None
    assert result.trace.validation.valid


@pytest.mark.asyncio
@pytest.mark.parametrize("evidence,run_id,expected", [("real", 100, "diagnosed"), ("ev_fake", 100, "abstained"), ("real", 999, "abstained")])
async def test_report_validates_real_evidence(evidence, run_id, expected):
    agent, context = setup_pipeline({"action": "final", "root_cause_category": "code_regression",
                                    "root_cause": "Authentication regression", "evidence_ids": [evidence]}, record_run_id=run_id)
    result = await diagnose_report(agent, context, conversation_id="test")
    assert result.report.status == expected
    assert result.trace.validation.valid == (expected == "diagnosed")
    if expected == "abstained":
        assert result.trace.stop_reason == "evidence_validation_failed"
        assert result.report.root_cause is None


@pytest.mark.asyncio
async def test_budget_exhausted():
    agent, context = setup_pipeline({"action": "abstain"})
    message = SimpleNamespace(tool_calls=[SimpleNamespace(id="1", function=SimpleNamespace(name="get_workflow_run", arguments="{}"))],
                              model_dump=lambda **kwargs: {"role": "assistant", "content": ""})
    from tools.ci_tools import build_ci_tools
    collector = SimpleNamespace(collect_workflow=AsyncMock(return_value=[]), collect_workflow_jobs=AsyncMock(), collect_job_logs=AsyncMock(), collect_commit_diff=AsyncMock())
    agent.runtime.tool_registry = ToolRegistry(build_ci_tools(collector))
    agent.runtime.max_tool_calls = 0
    agent.runtime.llm_service.chat_with_tools.return_value = message
    result = await diagnose_report(agent, context, conversation_id="test")
    assert result.report.status == "abstained"
    assert result.trace.stop_reason == "max_tool_calls_exceeded"
    collector.collect_workflow.assert_not_awaited()


@pytest.mark.asyncio
async def test_unrecoverable_error():
    from errors.llm import LLMUnavailableError
    agent, context = setup_pipeline({}, error=LLMUnavailableError("down"))
    result = await diagnose_report(agent, context, conversation_id="test")
    assert result.report.status == "failed"
    assert result.report.error == "llm_unavailable"


@pytest.mark.asyncio
async def test_save_execution(tmp_path):
    from scripts.diagnosis_run import save_execution
    from models.diagnosis_trace import DiagnosisExecution
    agent, context = setup_pipeline({"action": "abstain", "reason": "No logs"})
    result = await diagnose_report(agent, context, conversation_id="save")
    save_execution(result, str(tmp_path))
    report_path = next(tmp_path.rglob("diagnosis_report.json"))
    trace_path = next(tmp_path.rglob("diagnosis_trace.json"))
    restored = DiagnosisExecution(report=json.loads(report_path.read_text()), trace=json.loads(trace_path.read_text()))
    assert restored == result


@pytest.mark.asyncio
async def test_cli_pipeline_collects_tool_evidence(monkeypatch):
    import re
    from models.github import JobLogs, WorkflowJob
    from scripts.diagnosis_run import diagnose_run
    from unittest.mock import MagicMock

    client = MagicMock()
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    client.get_workflow_run = AsyncMock(return_value=WorkflowRun(
        id=100, event="push", status="completed", head_sha="abc123"))
    client.list_workflow_jobs = AsyncMock(return_value=[WorkflowJob(
        id=42, run_id=100, name="test", status="completed", conclusion="failure")])
    client.get_job_logs = AsyncMock(return_value=JobLogs(job_id=42, content="Dependency server unavailable"))
    monkeypatch.setattr("clients.github_client.GitHubClient", lambda **kwargs: client)
    calls = []

    async def chat(messages, tools):
        calls.append(messages.copy())
        if len(calls) == 1:
            payload = {"role": "assistant", "tool_calls": [{"id": "1", "type": "function", "function": {
                "name": "get_job_logs", "arguments": '{"job_id":42}'}}]}
            return SimpleNamespace(tool_calls=[SimpleNamespace(id="1", function=SimpleNamespace(
                name="get_job_logs", arguments='{"job_id":42}'))], model_dump=lambda **kwargs: payload)
        evidence_id = re.search(r"Evidence ID: (ev_\w+)", messages[-1]["content"]).group(1)
        return SimpleNamespace(tool_calls=None, content=json.dumps({
            "action": "final", "root_cause_category": "dependency_failure",
            "root_cause": "Dependency server unavailable", "evidence_ids": [evidence_id],
        }))

    monkeypatch.setattr("generation.llm.LLMService", lambda: SimpleNamespace(chat_with_tools=chat))
    result = await diagnose_run("o", "r", 100)
    assert result.report.status == "diagnosed"
    assert result.trace.validation.valid
    assert result.trace.tool_calls == 1
    assert result.trace.llm_iterations == 2
    assert result.trace.validation.warnings  # Free-form logs do not validate causal claims.
    assert client.get_job_logs.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("decision,reason", [
    ({"action": "final", "root_cause": "Regression", "evidence_ids": ["real"]}, "report_schema_invalid"),
    ({"action": "final", "status": "diagnosed"}, "evidence_validation_failed"),
])
async def test_incomplete_or_conflicting_output_abstains(decision, reason):
    agent, context = setup_pipeline(decision)
    result = await diagnose_report(agent, context, conversation_id="invalid")
    assert result.report.status == "abstained"
    assert result.trace.stop_reason == reason
    assert not result.trace.validation.valid
