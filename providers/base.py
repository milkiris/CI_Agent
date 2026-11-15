
from typing import Protocol

from models.github import WorkflowRun, WorkflowJob,JobLogs,CommitDiff



class CIDataProvider(Protocol):

    async def get_workflow_run(
        self,
        owner: str,
        repo: str,
        run_id: int,
    ) -> WorkflowRun:
        ...

    async def list_workflow_jobs(
        self,
        owner: str,
        repo: str,
        run_id: int,
        run_attempt: int | None = None,
    ) -> list[WorkflowJob]:
        ...

    async def get_job_logs(
        self,
        owner: str,
        repo: str,
        job_id: int,
    ) -> JobLogs:
        ...

    async def get_commit_diff(
        self,
        owner: str,
        repo: str,
        base_sha: str,
        head_sha: str,
    ) -> CommitDiff:
        ...
