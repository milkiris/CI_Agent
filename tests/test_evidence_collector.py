
from unittest.mock import AsyncMock

import pytest

from models.github import (
    WorkflowRun,
    WorkflowJob,
    JobLogs,
    CommitDiff,
    ChangedFile,
)
from investigation.evidence_store import EvidenceStore
from investigation.evidence_collector import EvidenceCollector
from errors.evidence import InvestigationScopeError


@pytest.fixture
def provider():
    mock = AsyncMock()

    mock.get_workflow_run.return_value = WorkflowRun(
        id=123,
        name="CI",
        event="push",
        status="completed",
        conclusion="failure",
        head_sha="bbb",
        run_attempt=1,
    )

    mock.list_workflow_jobs.return_value = [
        WorkflowJob(
            id=456,
            run_id=123,
            name="unit-tests",
            status="completed",
            conclusion="failure",
            steps=[],
        )
    ]

    mock.get_job_logs.return_value = JobLogs(
        job_id=456,
        content="E AssertionError: wrong status",
        truncated=False,
    )

    mock.get_commit_diff.return_value = CommitDiff(
        base_sha="aaa",
        head_sha="bbb",
        files=[
            ChangedFile(
                filename="src/auth.py",
                status="modified",
                additions=1,
                deletions=1,
                patch="@@ -1 +1 @@\n-old\n+new\n",
            )
        ],
        additions=1,
        deletions=1,
    )

    return mock


@pytest.fixture
def collector(provider):
    return EvidenceCollector(
        provider=provider,
        store=EvidenceStore(),
        owner="owner",
        repo="repo",
        run_id=123,
        run_attempt=1,
        allowed_job_ids={456},
        allowed_diff=("aaa", "bbb"),
    )


@pytest.mark.asyncio
async def test_collect_workflow(collector, provider):

    records = await collector.collect_workflow()

    assert len(records) == 1
    assert records[0].source_type == "workflow"

    provider.get_workflow_run.assert_awaited_once_with(
        "owner", "repo", 123
    )


@pytest.mark.asyncio
async def test_collect_job_logs(collector, provider):

    records = await collector.collect_job_logs(456)

    assert len(records) == 1
    assert records[0].source_type == "job_log"
    assert "AssertionError" in records[0].content

    provider.get_job_logs.assert_awaited_once_with(
        "owner", "repo", 456
    )


@pytest.mark.asyncio
async def test_duplicate_collection(collector):

    first = await collector.collect_job_logs(456)
    second = await collector.collect_job_logs(456)

    assert first[0].evidence_id == (
        second[0].evidence_id
    )

    assert len(collector.store) == 1


@pytest.mark.asyncio
async def test_job_scope_restriction(
    collector, provider
):

    with pytest.raises(InvestigationScopeError):
        await collector.collect_job_logs(999)

    provider.get_job_logs.assert_not_awaited()


@pytest.mark.asyncio
async def test_diff_scope_restriction(
    collector, provider
):

    with pytest.raises(InvestigationScopeError):
        await collector.collect_commit_diff(
            "unknown_base",
            "unknown_head",
        )

    provider.get_commit_diff.assert_not_awaited()


@pytest.mark.asyncio
async def test_collect_commit_diff(
    collector, provider
):

    records = await collector.collect_commit_diff(
        "aaa", "bbb"
    )

    assert len(records) == 1
    assert records[0].source_type == "git_diff"
    assert "src/auth.py" in records[0].content

    provider.get_commit_diff.assert_awaited_once_with(
        "owner", "repo", "aaa", "bbb"
    )


@pytest.mark.asyncio
async def test_workflow_jobs_attempt(
    collector, provider
):

    records = await collector.collect_workflow_jobs()

    assert len(records) == 1

    provider.list_workflow_jobs.assert_awaited_once_with(
        "owner",
        "repo",
        123,
        run_attempt=1,
    )


@pytest.mark.asyncio
async def test_log_timeout_propagates(
    collector, provider
):
    from errors.github import GitHubTimeoutError

    provider.get_job_logs.side_effect = (
        GitHubTimeoutError("timeout")
    )

    with pytest.raises(GitHubTimeoutError):
        await collector.collect_job_logs(456)

    assert len(collector.store) == 0
