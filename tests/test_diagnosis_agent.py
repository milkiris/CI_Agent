
# tests/test_diagnosis_agent.py

import json
from agents.context_builder import ContextBuilder
from core.agent_runtime import AgentRuntime
from memory.conversation_store import ConversationStore
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from agents.diagnosis_agent import DiagnosisAgent
from models.diagnosis import AgentDecision
from models.evidence_record import EvidenceRecord

from investigation.evidence_store import EvidenceStore

from tools.ci_tools import build_ci_tools
from tools.registry import ToolRegistry


# ==========================================
# 1. Mock LLM
# ==========================================

class MockDecisionSource:

    def __init__(self, decisions):
        self.decisions = list(decisions)
        self.call_count = 0
        self.received_messages = []

    async def chat_with_tools(self, messages, tools):
        self.call_count += 1
        self.received_messages.append(
            [message.copy() for message in messages]
        )

        decision = self.decisions.pop(0)
        if decision.action != "tool":
            return SimpleNamespace(tool_calls=None, content=decision.model_dump_json(exclude={"tool_name", "arguments"}))
        payload = {"role": "assistant", "content": None, "tool_calls": [{
            "id": str(self.call_count), "type": "function", "function": {
                "name": decision.tool_name, "arguments": json.dumps(decision.arguments)}}]}
        return SimpleNamespace(
            tool_calls=[SimpleNamespace(id=str(self.call_count), function=SimpleNamespace(
                name=decision.tool_name, arguments=json.dumps(decision.arguments)))],
            model_dump=lambda **kwargs: payload,
        )


# ==========================================
# 2. Test fixtures
# ==========================================

@pytest.fixture
def evidence():
    return EvidenceRecord.create(
        source_type="failure_signal",
        source_ref="job/456/signal/test_001",
        content="ValueError: Intentional regression",
        truncated=False,
    )


@pytest.fixture
def investigation():
    # Only fields used directly by DiagnosisAgent.
    return SimpleNamespace(
        failure_context=SimpleNamespace(
            workflow=SimpleNamespace(id=123)
        )
    )



def make_agent(
    decisions,
    evidence,
    *,
    initial_evidence=True,
):
    """
    Build real Agent + Registry + Store,
    with mocked LLM, Collector and ContextBuilder.
    """

    store = EvidenceStore()

    # Mock the actual collection methods.
    collector = SimpleNamespace(
        collect_workflow=AsyncMock(return_value=[]),
        collect_workflow_jobs=AsyncMock(return_value=[]),
        collect_job_logs=AsyncMock(),
        collect_commit_diff=AsyncMock(return_value=[]),
    )

    # Simulate a successful collection that saves evidence.
    async def collect_logs(job_id):
        store.add(evidence)
        return [evidence]

    collector.collect_job_logs.side_effect = collect_logs

    registry = ToolRegistry(
        build_ci_tools(collector)
    )

    # Mock only ContextBuilder's formatting behavior.
    builder = ContextBuilder()
    builder.register_initial_evidence = Mock()
    builder.build_initial_context = Mock()
    builder.build_tool_observation = Mock(wraps=builder.build_tool_observation)

    def register_initial(investigation, actual_store, state):
        if initial_evidence:
            saved = actual_store.add(evidence)
            state.add_evidence(saved.evidence_id)

    builder.register_initial_evidence.side_effect = (
        register_initial
    )

    builder.build_initial_context.return_value = (
        "CI failure investigation context"
    )

    llm = MockDecisionSource(decisions)

    agent = DiagnosisAgent(
        runtime=AgentRuntime(llm, registry, ConversationStore(), builder),
        store=store,
        context_builder=builder,
    )

    return agent, llm, collector, builder, store


# ==========================================
# Test A: Direct diagnosis
# ==========================================

@pytest.mark.asyncio
async def test_direct_diagnosis_without_tools(
    investigation,
    evidence,
):
    decisions = [
        AgentDecision(
            action="final",
            root_cause="Possible code regression",
            evidence_ids=[evidence.evidence_id],
        ),
    ]

    agent, llm, collector, builder, store = make_agent(
        decisions,
        evidence,
        initial_evidence=True,
    )

    draft = await agent.diagnose(investigation, conversation_id="test")

    assert draft.status == "proposed"
    assert draft.tool_calls == 0
    assert draft.steps == 0
    assert draft.evidence_ids == [evidence.evidence_id]

    assert llm.call_count == 1

    # No unnecessary GitHub data collection.
    collector.collect_job_logs.assert_not_awaited()
    collector.collect_commit_diff.assert_not_awaited()
    collector.collect_workflow.assert_not_awaited()
    collector.collect_workflow_jobs.assert_not_awaited()

    assert store.get(evidence.evidence_id) is not None


# ==========================================
# Test B: Tool call -> observation -> abstain
# ==========================================

@pytest.mark.asyncio
async def test_agent_calls_tool_and_observes_result(
    investigation,
    evidence,
):
    decisions = [
        AgentDecision(
            action="tool",
            tool_name="get_job_logs",
            arguments={"job_id": 456},
        ),
        AgentDecision(
            action="abstain",
            reason="Need stronger causal evidence",
        ),
    ]

    agent, llm, collector, builder, store = make_agent(
        decisions,
        evidence,
        initial_evidence=False,
    )

    draft = await agent.diagnose(investigation, conversation_id="test")

    assert draft.status == "abstained"
    assert draft.tool_calls == 1
    assert draft.steps == 1

    collector.collect_job_logs.assert_awaited_once_with(
        job_id=456
    )

    # Confirm the observation was constructed.
    builder.build_tool_observation.assert_called_once()

    # Confirm it was included in the second LLM request.
    second_messages = llm.received_messages[1]

    assert any(
        evidence.evidence_id in (message.get("content") or "")
        for message in second_messages
    )

    assert store.get(evidence.evidence_id) is not None


# ==========================================
# Test C: Duplicate call blocked
# ==========================================

@pytest.mark.asyncio
async def test_duplicate_tool_call_blocked(
    investigation,
    evidence,
):
    decisions = [
        AgentDecision(
            action="tool",
            tool_name="get_job_logs",
            arguments={"job_id": 456},
        ),
        AgentDecision(
            action="tool",
            tool_name="get_job_logs",
            arguments={"job_id": 456},
        ),
        AgentDecision(
            action="abstain",
            reason="No further evidence",
        ),
    ]

    agent, llm, collector, builder, store = make_agent(
        decisions,
        evidence,
        initial_evidence=False,
    )

    draft = await agent.diagnose(investigation, conversation_id="test")

    assert draft.status == "abstained"
    assert draft.tool_calls == 1
    assert draft.steps == 2

    # Provider handler must execute only once.
    collector.collect_job_logs.assert_awaited_once_with(
        job_id=456
    )

    assert llm.call_count == 3

    # Third decision should receive the blocked-call feedback.
    third_messages = llm.received_messages[2]

    assert any(
        "already been attempted" in (message.get("content") or "").lower()
        for message in third_messages
    )


# ==========================================
# Test D: Fabricated evidence rejected
# ==========================================

@pytest.mark.asyncio
async def test_fake_evidence_id_rejected(
    investigation,
    evidence,
):
    decisions = [
        AgentDecision(
            action="final",
            root_cause="Code regression",
            evidence_ids=["nonexistent_evidence"],
        ),
    ]

    agent, llm, collector, builder, store = make_agent(
        decisions,
        evidence,
        initial_evidence=True,
    )

    draft = await agent.diagnose(investigation, conversation_id="test")

    assert draft.status == "abstained"
    assert draft.tool_calls == 0
    assert draft.evidence_ids == []
    assert draft.steps == 0

    assert draft.stop_reason in {
        "unsupported_diagnosis",
        "invalid_evidence_reference",
    }



@pytest.mark.asyncio
async def test_invalid_arguments_do_not_consume_budget(
    investigation,
    evidence,
):
    decisions = [
        AgentDecision(
            action="tool",
            tool_name="get_job_logs",
            arguments={"job_id": -5},
        ),
        AgentDecision(
            action="abstain",
            reason="Invalid arguments",
        ),
    ]

    agent, llm, collector, builder, store = make_agent(
        decisions,
        evidence,
        initial_evidence=False,
    )

    draft = await agent.diagnose(investigation, conversation_id="test")

    assert draft.status == "abstained"
    assert draft.steps == 1
    assert draft.tool_calls == 0

    collector.collect_job_logs.assert_not_awaited()

    # The Agent should receive an error and continue.
    assert any(
        "validation_error" in (message.get("content") or "")
        for message in llm.received_messages[1]
    )


@pytest.mark.asyncio
async def test_max_steps_stops_agent(
    investigation,
    evidence,
):
    decisions = [
        AgentDecision(
            action="tool",
            tool_name="unknown_tool",
            arguments={},
        )
        for _ in range(5)
    ]

    agent, llm, collector, builder, store = make_agent(
        decisions,
        evidence,
        initial_evidence=False,
    )

    agent.runtime.max_iteration = 3
    draft = await agent.diagnose(investigation, conversation_id="test")

    assert draft.status == "abstained"
    assert draft.steps == 3
    assert draft.tool_calls == 0

    # The fourth LLM request must not happen.
    assert llm.call_count == 3

    collector.collect_job_logs.assert_not_awaited()


@pytest.mark.asyncio
async def test_tool_budget_blocks_second_call(
    investigation,
    evidence,
):
    decisions = [
        AgentDecision(
            action="tool",
            tool_name="get_job_logs",
            arguments={"job_id": 456},
        ),
        AgentDecision(
            action="tool",
            tool_name="get_job_logs",
            arguments={"job_id": 789},
        ),
        AgentDecision(
            action="abstain",
            reason="Tool budget exhausted",
        ),
    ]

    agent, llm, collector, builder, store = make_agent(
        decisions,
        evidence,
        initial_evidence=False,
    )

    agent.runtime.max_tool_calls = 1
    draft = await agent.diagnose(investigation, conversation_id="test")

    assert draft.status == "abstained"
    assert draft.tool_calls == 1

    collector.collect_job_logs.assert_awaited_once_with(
        job_id=456
    )

    # No second request to Collector.
    assert collector.collect_job_logs.await_count == 1

    assert draft.stop_reason == "max_tool_calls_exceeded"
    assert llm.call_count == 2


@pytest.mark.asyncio
async def test_tool_timeout_allows_recovery(
    investigation,
    evidence,
):
    import asyncio

    decisions = [
        AgentDecision(
            action="tool",
            tool_name="get_job_logs",
            arguments={"job_id": 456},
        ),
        AgentDecision(
            action="abstain",
            reason="Log retrieval timed out",
        ),
    ]

    agent, llm, collector, builder, store = make_agent(
        decisions,
        evidence,
        initial_evidence=False,
    )

    async def slow_collect(job_id):
        await asyncio.sleep(1)
        return [evidence]

    collector.collect_job_logs.side_effect = slow_collect

    # Short timeout for test only.
    tool = agent.runtime.tool_registry.get("get_job_logs")
    assert tool is not None
    tool.timeout_seconds = 0.01

    draft = await agent.diagnose(investigation, conversation_id="test")

    assert draft.status == "abstained"
    assert draft.tool_calls == 1
    assert draft.steps == 1

    assert any(
        "timeout" in item
        for item in draft.missing_evidence
    )

    collector.collect_job_logs.assert_awaited_once_with(
        job_id=456
    )


@pytest.mark.asyncio
async def test_collected_evidence_can_support_final(investigation, evidence):
    agent, llm, collector, builder, store = make_agent([
        AgentDecision(action="tool", tool_name="get_job_logs", arguments={"job_id": 456}),
        AgentDecision(action="final", root_cause="Regression", evidence_ids=[evidence.evidence_id]),
    ], evidence, initial_evidence=False)
    draft = await agent.diagnose(investigation, conversation_id="collected")
    assert draft.status == "proposed"
    assert draft.evidence_ids == [evidence.evidence_id]
    history = await agent.runtime.conversation_store.get_messages("collected")
    assert [message["role"] for message in history] == ["user", "assistant"]
    assert "CI Failure Investigation Agent" in llm.received_messages[0][0]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("answer,reason", [
    ("not JSON", "invalid_final_output"),
    ('{"action":"final","evidence_ids":["x"]}', "missing_root_cause"),
    ('{"action":"final","root_cause":"Regression"}', "missing_evidence"),
])
async def test_invalid_final_response(investigation, evidence, answer, reason):
    agent, llm, *_ = make_agent([], evidence)
    llm.chat_with_tools = AsyncMock(return_value=SimpleNamespace(content=answer, tool_calls=None))
    draft = await agent.diagnose(investigation, conversation_id="invalid")
    assert draft.status == "abstained"
    assert draft.stop_reason == reason

@pytest.mark.asyncio
async def test_runtime_recovers_partially_saved_evidence(investigation, evidence):
    agent, llm, collector, builder, store = make_agent([
        AgentDecision(action="tool", tool_name="get_job_logs", arguments={"job_id": 456}),
        AgentDecision(action="final", root_cause="Regression", evidence_ids=[evidence.evidence_id]),
    ], evidence, initial_evidence=False)

    async def partial_failure(job_id):
        store.add(evidence)
        raise RuntimeError("Failure after evidence save")

    collector.collect_job_logs.side_effect = partial_failure
    draft = await agent.diagnose(investigation, conversation_id="partial")
    assert draft.status == "proposed"
    assert draft.evidence_ids == [evidence.evidence_id]
    assert draft.missing_evidence == ["get_job_logs: execution_error"]
    assert draft.tool_calls == 1

@pytest.mark.asyncio
async def test_runtime_deduplicates_normalized_arguments(investigation, evidence):
    agent, llm, collector, *_ = make_agent([
        AgentDecision(action="tool", tool_name="get_job_logs", arguments={"job_id": "456"}),
        AgentDecision(action="tool", tool_name="get_job_logs", arguments={"job_id": 456}),
        AgentDecision(action="abstain", reason="No further evidence"),
    ], evidence)
    draft = await agent.diagnose(investigation, conversation_id="normalized")
    collector.collect_job_logs.assert_awaited_once_with(job_id=456)
    assert draft.tool_calls == 1
    assert draft.steps == 2
    assert draft.llm_iterations == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["history", "llm", "tool", "callback"])
async def test_whole_run_deadline(investigation, evidence, phase):
    import asyncio
    cancelled = asyncio.Event()

    async def slow(*args, **kwargs):
        try:
            await asyncio.sleep(10)
        finally:
            cancelled.set()

    agent, llm, collector, *_ = make_agent([
        AgentDecision(action="tool", tool_name="get_job_logs", arguments={"job_id": 456}),
    ], evidence)
    agent.runtime.max_run_seconds = 0.01
    if phase == "history":
        agent.runtime.conversation_store.get_messages = slow
    elif phase == "llm":
        llm.chat_with_tools = slow
    elif phase == "tool":
        collector.collect_job_logs.side_effect = slow
    else:
        agent.runtime.on_tool_result = slow
    draft = await agent.diagnose(investigation, conversation_id="deadline")
    assert draft.status == "abstained"
    assert draft.stop_reason == "run_timeout"
    assert draft.tool_calls == (1 if phase in {"tool", "callback"} else 0)
    assert draft.llm_iterations == (0 if phase == "history" else 1)
    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_runtime_external_cancellation_propagates(investigation, evidence):
    import asyncio
    entered = asyncio.Event()

    async def waiting(**kwargs):
        entered.set()
        await asyncio.Event().wait()

    agent, llm, *_ = make_agent([], evidence)
    llm.chat_with_tools = waiting
    task = asyncio.create_task(agent.diagnose(investigation, conversation_id="cancel"))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_abstention_has_stable_code_and_separate_message(investigation, evidence):
    agent, *_ = make_agent([AgentDecision(action="abstain", reason="Need more logs")], evidence)
    draft = await agent.diagnose(investigation, conversation_id="reason")
    assert draft.stop_reason == "insufficient_evidence"
    assert draft.message == "Need more logs"


@pytest.mark.asyncio
@pytest.mark.parametrize("error_name,code", [
    ("LLMTimeoutError", "llm_timeout"),
    ("LLMUnavailableError", "llm_unavailable"),
    ("ValueError", "runtime_exception"),
])
async def test_llm_failure_stop_codes(investigation, evidence, error_name, code):
    from errors import llm as errors
    error = ValueError if error_name == "ValueError" else getattr(errors, error_name)
    agent, llm, *_ = make_agent([], evidence)
    llm.chat_with_tools = AsyncMock(side_effect=error("private detail"))
    draft = await agent.diagnose(investigation, conversation_id="llm-error")
    assert draft.status == "failed"
    assert draft.stop_reason == code
    assert draft.message
    assert "private detail" not in draft.message


@pytest.mark.asyncio
@pytest.mark.parametrize("arguments", ["{", "[]", "null"])
async def test_parse_error_code_matches_observation(investigation, evidence, arguments):
    agent, llm, collector, *_ = make_agent([], evidence)
    message = SimpleNamespace(
        tool_calls=[SimpleNamespace(id="1", function=SimpleNamespace(
            name="get_job_logs", arguments=arguments))],
        model_dump=lambda **kwargs: {"role": "assistant", "content": ""},
    )
    llm.chat_with_tools = AsyncMock(side_effect=[message, SimpleNamespace(tool_calls=None, content="done")])
    result = await agent.runtime.run("parse", "test")
    assert result.steps[0].error == result.steps[0].observation["error_type"] == "invalid_tool_arguments"
    assert result.total_tool_calls == 0
    collector.collect_job_logs.assert_not_awaited()


@pytest.mark.asyncio
async def test_unknown_tool_uses_registry_error_code(evidence):
    agent, *_ = make_agent([
        AgentDecision(action="tool", tool_name="absent", arguments={}),
        AgentDecision(action="abstain", reason="No tool"),
    ], evidence)
    result = await agent.runtime.run("unknown", "test")
    registry_error = await agent.runtime.tool_registry.invoke("absent", {})
    assert result.steps[0].error == result.steps[0].observation["error_type"] == registry_error.error_type
