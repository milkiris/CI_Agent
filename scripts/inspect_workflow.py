# scripts/inspect_workflow.py
import argparse
import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv

from clients.github_client import GitHubClient
from models.github import FailureContext
from providers.base import CIDataProvider
from providers.github_rest import GitHubRESTProvider


async def inspect(
    provider: CIDataProvider,
    owner: str,
    repo: str,
    run_id: int,
    base_sha: str | None,
    head_sha: str | None,
):
    """调用 Provider，收集证据并生成 FailureContext"""
    
    # 1. Workflow
    workflow = await provider.get_workflow_run(
        owner, repo, run_id
    )
    print("[OK] Workflow retrieved")

    # 2. Jobs
    jobs = await provider.list_workflow_jobs(
        owner,
        repo,
        run_id,
        run_attempt=workflow.run_attempt,
    )
    print(f"[OK] {len(jobs)} jobs retrieved")

    # 3. Failed Jobs
    failed_jobs = [
        job for job in jobs
        if job.conclusion == "failure"
    ]
    print(
        f"[OK] {len(failed_jobs)} failed jobs found"
    )

    # 4. Logs
    logs = []

    for job in failed_jobs:
        result = await provider.get_job_logs(
            owner, repo, job.id
        )
        logs.append(result)

    print("[OK] Job logs retrieved")

    # 5. Commit Diff
    diff = None

    if base_sha and head_sha:
        diff = await provider.get_commit_diff(
            owner, repo, base_sha, head_sha
        )
        print("[OK] Commit diff retrieved")

    # 6. Assemble context
    context = FailureContext(
        workflow=workflow,
        failed_jobs=failed_jobs,
        logs=logs,
        commit_diff=diff,
    )

    output = Path("artifacts/failure_context.json")
    output.parent.mkdir(
        parents=True, exist_ok=True
    )

    output.write_text(
        context.model_dump_json(indent=2),
        encoding="utf-8",
    )

    print(f"[OK] FailureContext saved: {output}")

async def run(args):
    load_dotenv()

    token = os.getenv("GITHUB_TOKEN")

    async with GitHubClient(token=token) as client:
        provider = GitHubRESTProvider(client)

        await inspect(
            provider=provider,
            owner=args.owner,
            repo=args.repo,
            run_id=args.run_id,
            base_sha=args.base_sha,
            head_sha=args.head_sha,
        )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--owner", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument(
        "--run-id", type=int, required=True
    )

    parser.add_argument("--base-sha")
    parser.add_argument("--head-sha")

    args = parser.parse_args()

    if bool(args.base_sha) != bool(args.head_sha):
        parser.error(
            "--base-sha and --head-sha "
            "must be supplied together"
        )

    asyncio.run(run(args))


if __name__ == "__main__":
    main()