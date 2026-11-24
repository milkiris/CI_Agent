
# tests/test_diagnosis_agent.py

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

    async def next_decision(self, messages, tool_names):
        self.call_count += 1
        self.received_messages.append(
            [message.copy() for message in messages]
        )

        return self.decisions.pop(0)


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


class NeverStopPolicy:
    """
    Let DiagnosisAgent handle its own max_steps.
    Do not stop tests prematurely.
    """

    def check(self, state, elapsed_seconds, max_seconds):
        return SimpleNamespace(
            should_stop=False,
            reason=None,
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
    builder = Mock()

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

    builder.build_tool_observation.return_value = (
        f"Evidence ID: {evidence.evidence_id}\n"
        f"Content: {evidence.content}"
    )

    llm = MockDecisionSource(decisions)

    agent = DiagnosisAgent(
        decision_source=llm,
        registry=registry,
        store=store,
        context_builder=builder,
        stop_policy=NeverStopPolicy(),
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

    draft = await agent.diagnose(investigation)

    assert draft.status == "proposed"
    assert draft.tool_calls == 0
    assert draft.steps == 1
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

    draft = await agent.diagnose(investigation)

    assert draft.status == "abstained"
    assert draft.tool_calls == 1
    assert draft.steps == 2

    collector.collect_job_logs.assert_awaited_once_with(
        job_id=456
    )

    # Confirm the observation was constructed.
    builder.build_tool_observation.assert_called_once()

    # Confirm it was included in the second LLM request.
    second_messages = llm.received_messages[1]

    assert any(
        evidence.evidence_id in message["content"]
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

    draft = await agent.diagnose(investigation)

    assert draft.status == "abstained"
    assert draft.tool_calls == 1
    assert draft.steps == 3

    # Provider handler must execute only once.
    collector.collect_job_logs.assert_awaited_once_with(
        job_id=456
    )

    assert llm.call_count == 3

    # Third decision should receive the blocked-call feedback.
    third_messages = llm.received_messages[2]

    assert any(
        "blocked" in message["content"].lower()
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

    draft = await agent.diagnose(investigation)

    assert draft.status == "abstained"
    assert draft.tool_calls == 0
    assert draft.evidence_ids == []
    assert draft.steps == 1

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

    draft = await agent.diagnose(investigation)

    assert draft.status == "abstained"
    assert draft.steps == 2
    assert draft.tool_calls == 0

    collector.collect_job_logs.assert_not_awaited()

    # The Agent should receive an error and continue.
    assert any(
        "validation_error" in message["content"]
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

    draft = await agent.diagnose(
        investigation,
        max_steps=3,
    )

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

    draft = await agent.diagnose(
        investigation,
        max_steps=5,
        max_tool_calls=1,
    )

    assert draft.status == "abstained"
    assert draft.tool_calls == 1

    collector.collect_job_logs.assert_awaited_once_with(
        job_id=456
    )

    # No second request to Collector.
    assert collector.collect_job_logs.await_count == 1

    # The second request was blocked.
    assert any(
        "blocked" in message["content"].lower()
        for message in llm.received_messages[2]
    )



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
    tool = agent.registry.get("get_job_logs")
    assert tool is not None
    tool.timeout_seconds = 0.01

    draft = await agent.diagnose(investigation)

    assert draft.status == "abstained"
    assert draft.tool_calls == 1
    assert draft.steps == 2

    assert any(
        "timeout" in item
        for item in draft.missing_evidence
    )

    collector.collect_job_logs.assert_awaited_once_with(
        job_id=456
    )

