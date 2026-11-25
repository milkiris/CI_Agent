
# tests/test_ci_tools.py

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from errors.evidence import (
    InvestigationScopeError,
    EvidenceIntegrityError,
)

from models.evidence_record import EvidenceRecord

from tools.base import ToolError
from tools.ci_tools import build_ci_tools, CIEvidenceOutput
from tools.registry import ToolRegistry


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


@pytest.mark.asyncio
async def test_successful_tool_call(
    registry, collector, evidence
):
    result = await registry.invoke(
        tool_name="get_job_logs",
        arguments={"job_id": 101},
    )

    assert isinstance(result, CIEvidenceOutput)
    assert result.evidence_ids == [evidence.evidence_id]


    collector.collect_job_logs.assert_awaited_once_with(
        job_id=101
    )


@pytest.mark.asyncio
async def test_invalid_tool_arguments(
    registry, collector
):
    result = await registry.invoke(
        "get_job_logs",
        {"job_id": -5},
    )

    assert isinstance(result, ToolError)
    assert result.error_type == "validation_error"

    # Invalid arguments must not reach the collector
    collector.collect_job_logs.assert_not_awaited()


@pytest.mark.asyncio
async def test_unknown_tool(
    registry
):
    result = await registry.invoke(
        "unknown_tool",
        {},
    )

    assert isinstance(result, ToolError)
    assert result.error_type == "tool_not_found"


@pytest.mark.asyncio
async def test_scope_error(
    registry, collector
):
    collector.collect_job_logs.side_effect = (
        InvestigationScopeError(
            "Job ID is outside investigation scope"
        )
    )

    result = await registry.invoke(
        "get_job_logs",
        {"job_id": 999},
    )

    assert isinstance(result, ToolError)
    assert result.error_type == "scope_error"


    collector.collect_job_logs.assert_awaited_once_with(
        job_id=999
    )


@pytest.mark.asyncio
async def test_evidence_integrity_error(
    registry, collector
):
    collector.collect_job_logs.side_effect = (
        EvidenceIntegrityError("Job log ID mismatch")
    )

    result = await registry.invoke(
        "get_job_logs",
        {"job_id": 101},
    )

    assert isinstance(result, ToolError)
    assert result.error_type == "evidence_integrity_error"


@pytest.mark.asyncio
async def test_tool_timeout(
    registry, collector
):
    async def slow_handler(job_id):
        await asyncio.sleep(1)
        return []

    collector.collect_job_logs.side_effect = slow_handler

    tool = registry.get("get_job_logs")
    tool.timeout_seconds = 0.01

    result = await registry.invoke(
        "get_job_logs",
        {"job_id": 101},
    )

    assert isinstance(result, ToolError)
    assert result.error_type == "timeout"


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


@pytest.mark.asyncio
@pytest.mark.parametrize("error_name,code", [
    ("GitHubAuthError", "github_auth_error"),
    ("GitHubPermissionError", "github_permission_error"),
    ("GitHubNotFoundError", "github_not_found"),
    ("GitHubRateLimitError", "github_rate_limit"),
    ("GitHubServerError", "github_server_error"),
    ("GitHubTimeoutError", "github_timeout"),
    ("GitHubTransportError", "github_transport_error"),
    ("GitHubResponseError", "github_response_error"),
    ("GitHubError", "github_error"),
])
async def test_github_error_classification(registry, collector, error_name, code):
    from errors import github
    collector.collect_job_logs.side_effect = getattr(github, error_name)("private-url")
    result = await registry.invoke("get_job_logs", {"job_id": 101})
    assert result.error_type == code
    assert "private-url" not in result.message


@pytest.mark.asyncio
async def test_unknown_error_is_logged(registry, collector, caplog):
    collector.collect_job_logs.side_effect = RuntimeError("internal failure")
    result = await registry.invoke("get_job_logs", {"job_id": 101})
    assert result.error_type == "execution_error"
    assert "internal failure" not in result.message
    assert any(record.exc_info for record in caplog.records)
