# 命令行入口：把各个模块组装起来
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
    from generation.llm import LLMService
    from services.provider_diagnosis import diagnose_with_provider
    import os

    llm = LLMService()
    try:
        async with GitHubClient(token=os.getenv("GITHUB_TOKEN")) as client:
            return await diagnose_with_provider(client, owner, repo, run_id,
                                                base_sha=base_sha, llm=llm)
    finally:
        if getattr(llm, "client", None) is not None:
            await llm.client.close()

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
