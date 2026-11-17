# providers.github_rest.py

from clients.github_client import GitHubClient

from models.github import WorkflowRun,WorkflowJob,JobLogs, CommitDiff


class GitHubRESTProvider:

    def __init__(self, client: GitHubClient):
        self.client = client

    async def get_workflow_run(
        self,
        owner: str,
        repo: str,
        run_id: int,
    ) -> WorkflowRun:
        return await self.client.get_workflow_run(
            owner, repo, run_id
        )

    async def list_workflow_jobs(
        self,
        owner: str,
        repo: str,
        run_id: int,
        run_attempt: int | None = None,
    ) -> list[WorkflowJob]:
        return await self.client.list_workflow_jobs(
            owner, repo, run_id, run_attempt
        )

    async def get_job_logs(
        self,
        owner: str,
        repo: str,
        job_id: int,
    ) -> JobLogs:
        return await self.client.get_job_logs(
            owner, repo, job_id
        )

    async def get_commit_diff(
        self,
        owner: str,
        repo: str,
        base_sha: str,
        head_sha: str,
    ) -> CommitDiff:
        return await self.client.get_commit_diff(
            owner, repo, base_sha, head_sha
        )
