import asyncio
import argparse
import logging
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv

from agents.diagnosis_agent import DiagnosisAgent

from models.diagnosis_trace import (
    DiagnosisExecution,
    DiagnosisTrace,
)

from investigation.report_finalizer import failed_report

async def diagnose_run(
    owner: str, repo: str, run_id: int, *, base_sha: str | None = None,
) -> DiagnosisExecution:
    from clients.github_client import GitHubClient
    from models.github import FailureContext
    from services.investigation_service import InvestigationService
    from investigation.evidence_store import EvidenceStore
    from investigation.evidence_collector import EvidenceCollector
    from agents.context_builder import ContextBuilder
    from core.agent_runtime import AgentRuntime
    from generation.llm import LLMService
    from memory.conversation_store import ConversationStore
    from tools.ci_tools import build_ci_tools
    from tools.registry import ToolRegistry
    from services.diagnosis_service import diagnose_report
    import os

    async with GitHubClient(token=os.getenv("GITHUB_TOKEN")) as client:
        workflow = await client.get_workflow_run(owner, repo, run_id)
        if workflow.id != run_id:
            raise ValueError("Workflow ID mismatch")
        jobs = await client.list_workflow_jobs(owner, repo, run_id, workflow.run_attempt)
        if any(job.run_id != run_id for job in jobs):
            raise ValueError("Job workflow mismatch")
        failed = [job for job in jobs if job.conclusion == "failure"]
        logs = [await client.get_job_logs(owner, repo, job.id) for job in failed]
        if any(log.job_id != job.id for log, job in zip(logs, failed)):
            raise ValueError("Job log ID mismatch")
        diff = await client.get_commit_diff(owner, repo, base_sha, workflow.head_sha) if base_sha else None
        if diff is not None and (diff.base_sha != base_sha or diff.head_sha != workflow.head_sha):
            raise ValueError("Commit comparison mismatch")
        investigation = InvestigationService().build(FailureContext(
            workflow=workflow, failed_jobs=failed, logs=logs, commit_diff=diff))
        store = EvidenceStore()
        collector = EvidenceCollector(
            provider=client, store=store, owner=owner, repo=repo, run_id=run_id,
            run_attempt=workflow.run_attempt, allowed_job_ids={job.id for job in jobs},
            allowed_diff=(base_sha, workflow.head_sha) if base_sha else None,
            head_sha=workflow.head_sha,
        )
        builder = ContextBuilder()
        runtime = AgentRuntime(LLMService(), ToolRegistry(build_ci_tools(collector)),
                               ConversationStore(), builder)
        agent = DiagnosisAgent(runtime=runtime, store=store, context_builder=builder)
        return await diagnose_report(agent, investigation, conversation_id=str(uuid4()))

def save_execution(
    execution: DiagnosisExecution,
    output_dir: str = "artifacts",
) -> None:

    run_id = execution.report.run_id

    directory = (
        Path(output_dir)
        / str(run_id)
        / str(uuid4())
    )

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = directory / "diagnosis_report.json"
    trace_path = directory / "diagnosis_trace.json"

    report_path.write_text(
        execution.report.model_dump_json(indent=2),
        encoding="utf-8",
    )

    trace_path.write_text(
        execution.trace.model_dump_json(indent=2),
        encoding="utf-8",
    )

    print(f"Report saved to: {report_path}")
    print(f"Trace saved to: {trace_path}")


async def main():

    load_dotenv()

    parser = argparse.ArgumentParser(
        description="CI Failure Triage Agent"
    )

    parser.add_argument(
        "--owner",
        required=True,
    )

    parser.add_argument(
        "--repo",
        required=True,
    )

    parser.add_argument(
        "--run-id",
        required=True,
        type=int,
    )

    parser.add_argument("--base-sha", help="Optional comparison base commit")
    parser.add_argument("--output-dir", default="artifacts")
    args = parser.parse_args()

    try:

        execution = await diagnose_run(
            owner=args.owner,
            repo=args.repo,
            run_id=args.run_id,
            base_sha=args.base_sha,
        )

    except Exception as exc:

        execution = DiagnosisExecution(
            report=failed_report(
                run_id=args.run_id,
                error=type(exc).__name__,
            ),
            trace=DiagnosisTrace(
                run_id=args.run_id,
                stop_reason="unhandled_execution_error",
            ),
        )

        logging.getLogger(__name__).exception("Diagnosis execution failed")

    save_execution(execution, args.output_dir)

    print(
        execution.report.model_dump_json(
            indent=2
        )
    )


if __name__ == "__main__":
    asyncio.run(main())
