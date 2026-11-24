
# tests/test_ci_tools.py

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from agents.diagnosis_state import DiagnosisState
from errors.agent import ToolCallBlockedError
from errors.evidence import (
    InvestigationScopeError,
    EvidenceIntegrityError,
)

from models.evidence_record import EvidenceRecord

from tools.base import ToolError
from tools.ci_tools import build_ci_tools, CIEvidenceOutput
from tools.registry import ToolRegistry
from tools.ci_executor import invoke_ci_tool


# ----------------------------------------
# Fixtures
# ----------------------------------------

@pytest.fixture
def evidence():
    return EvidenceRecord.create(
        source_type="job_log",
        source_ref="owner/repo/jobs/101/logs",
        content="FAILED tests/test_auth.py::test_login",
        truncated=False,
    )


@pytest.fixture
def collector(evidence):
    """
    Mock EvidenceCollector.
    No real GitHub API calls.
    """
    return SimpleNamespace(
        collect_workflow=AsyncMock(return_value=[evidence]),
        collect_workflow_jobs=AsyncMock(return_value=[evidence]),
        collect_job_logs=AsyncMock(return_value=[evidence]),
        collect_commit_diff=AsyncMock(return_value=[evidence]),
    )


@pytest.fixture
def registry(collector):
    return ToolRegistry(build_ci_tools(collector))


@pytest.fixture
def state():
    return DiagnosisState(
        run_id=12345,
        max_tool_calls=3,
    )


# ----------------------------------------
# 1. Successful tool execution
# ----------------------------------------

@pytest.mark.asyncio
async def test_successful_tool_call(
    state, registry, collector, evidence
):
    result = await invoke_ci_tool(
        state=state,
        registry=registry,
        tool_name="get_job_logs",
        arguments={"job_id": 101},
    )

    assert isinstance(result, CIEvidenceOutput)
    assert result.evidence_ids == [evidence.evidence_id]

    assert state.tool_calls == 1
    assert evidence.evidence_id in state.evidence_ids

    collector.collect_job_logs.assert_awaited_once_with(
        job_id=101
    )


# ----------------------------------------
# 2. Duplicate tool call
# ----------------------------------------

@pytest.mark.asyncio
async def test_duplicate_tool_call(
    state, registry, collector
):
    await invoke_ci_tool(
        state,
        registry,
        "get_job_logs",
        {"job_id": 101},
    )

    with pytest.raises(
        ToolCallBlockedError,
        match="Duplicate tool call",
    ):
        await invoke_ci_tool(
            state,
            registry,
            "get_job_logs",
            {"job_id": 101},
        )

    assert state.tool_calls == 1

    # Duplicate must not execute again
    collector.collect_job_logs.assert_awaited_once()


# ----------------------------------------
# 3. Tool budget exceeded
# ----------------------------------------

@pytest.mark.asyncio
async def test_tool_budget_exceeded(
    state, registry, collector
):
    state.max_tool_calls = 1

    await invoke_ci_tool(
        state,
        registry,
        "get_job_logs",
        {"job_id": 101},
    )

    with pytest.raises(
        ToolCallBlockedError,
        match="Tool call budget exceeded",
    ):
        await invoke_ci_tool(
            state,
            registry,
            "get_job_logs",
            {"job_id": 102},
        )

    assert state.tool_calls == 1
    collector.collect_job_logs.assert_awaited_once()


# ----------------------------------------
# 4. Invalid arguments
# ----------------------------------------

@pytest.mark.asyncio
async def test_invalid_tool_arguments(
    state, registry, collector
):
    result = await invoke_ci_tool(
        state,
        registry,
        "get_job_logs",
        {"job_id": -5},
    )

    assert isinstance(result, ToolError)
    assert result.error_type == "validation_error"

    # Validation happens before budget consumption
    assert state.tool_calls == 0
    collector.collect_job_logs.assert_not_awaited()


# ----------------------------------------
# 5. Unknown tool
# ----------------------------------------

@pytest.mark.asyncio
async def test_unknown_tool(
    state, registry
):
    result = await invoke_ci_tool(
        state,
        registry,
        "unknown_tool",
        {},
    )

    assert isinstance(result, ToolError)
    assert result.error_type == "tool_not_found"
    assert state.tool_calls == 0


# ----------------------------------------
# 6. Investigation scope violation
# ----------------------------------------

@pytest.mark.asyncio
async def test_scope_error(
    state, registry, collector
):
    collector.collect_job_logs.side_effect = (
        InvestigationScopeError(
            "Job ID is outside investigation scope"
        )
    )

    result = await invoke_ci_tool(
        state,
        registry,
        "get_job_logs",
        {"job_id": 999},
    )

    assert isinstance(result, ToolError)
    assert result.error_type == "scope_error"

    assert state.tool_calls == 1
    assert state.evidence_ids == []
    assert "get_job_logs: scope_error" in state.missing_evidence

    collector.collect_job_logs.assert_awaited_once_with(
        job_id=999
    )


# ----------------------------------------
# 7. Evidence integrity error
# ----------------------------------------

@pytest.mark.asyncio
async def test_evidence_integrity_error(
    state, registry, collector
):
    collector.collect_job_logs.side_effect = (
        EvidenceIntegrityError("Job log ID mismatch")
    )

    result = await invoke_ci_tool(
        state,
        registry,
        "get_job_logs",
        {"job_id": 101},
    )

    assert isinstance(result, ToolError)
    assert result.error_type == "evidence_integrity_error"

    assert state.tool_calls == 1
    assert state.evidence_ids == []


# ----------------------------------------
# 8. Tool execution timeout
# ----------------------------------------

@pytest.mark.asyncio
async def test_tool_timeout(
    state, registry, collector
):
    async def slow_handler(job_id):
        await asyncio.sleep(1)
        return []

    collector.collect_job_logs.side_effect = slow_handler

    tool = registry.get("get_job_logs")
    tool.timeout_seconds = 0.01

    result = await invoke_ci_tool(
        state,
        registry,
        "get_job_logs",
        {"job_id": 101},
    )

    assert isinstance(result, ToolError)
    assert result.error_type == "timeout"

    assert state.tool_calls == 1
    assert state.evidence_ids == []
    assert "get_job_logs: timeout" in state.missing_evidence


# ----------------------------------------
# 9. Canonical argument deduplication
# ----------------------------------------

@pytest.mark.asyncio
async def test_canonical_arguments_deduplicated(
    state, registry, collector
):
    await invoke_ci_tool(
        state,
        registry,
        "get_job_logs",
        {"job_id": "101"},
    )

    with pytest.raises(
        ToolCallBlockedError,
        match="Duplicate tool call",
    ):
        await invoke_ci_tool(
            state,
            registry,
            "get_job_logs",
            {"job_id": 101},
        )

    assert state.tool_calls == 1
    collector.collect_job_logs.assert_awaited_once_with(
        job_id=101
    )


@pytest.mark.asyncio
async def test_registry_invokes_ci_tool(
    registry, collector, evidence
):
    # 1. Verify registration
    assert "get_job_logs" in registry.names()

    tool = registry.get("get_job_logs")
    assert tool is not None

    # 2. Invoke through Registry
    result = await registry.invoke(
        "get_job_logs",
        {"job_id": 101},
    )

    # 3. Validate output
    assert isinstance(result, CIEvidenceOutput)
    assert result.evidence_ids == [
        evidence.evidence_id
    ]

    # 4. Verify underlying handler
    collector.collect_job_logs.assert_awaited_once_with(
        job_id=101
    )
    


# Add to tests/test_ci_tools.py

@pytest.mark.asyncio
async def test_executor_recovers_partially_saved_evidence(
    state,
    registry,
    collector,
    evidence,
):
    from investigation.evidence_store import EvidenceStore
    from tools.ci_executor import invoke_ci_tool

    store = EvidenceStore()

    async def partial_failure(job_id):
        # Storage succeeded.
        store.add(evidence)

        # But the Collector failed before returning.
        raise RuntimeError("Failure after evidence save")

    collector.collect_job_logs.side_effect = partial_failure

    result = await invoke_ci_tool(
        state=state,
        registry=registry,
        # store=store,
        tool_name="get_job_logs",
        arguments={"job_id": 101},
    )

    assert isinstance(result, ToolError)
    assert result.error_type == "execution_error"

    # The finally reconciliation restores the reference.
    assert evidence.evidence_id in state.evidence_ids

    assert store.get(evidence.evidence_id) is not None

    assert state.tool_calls == 1


