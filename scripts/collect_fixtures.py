"""Freeze provider responses without invoking an LLM or diagnosis agent.

python -m scripts.collect_fixtures --all
python -m scripts.collect_fixtures --case-id code_001
python -m scripts.collect_fixtures --case-id unknown_001
"""
import argparse
import asyncio
import json
import os
import tempfile
from pathlib import Path

from dotenv import load_dotenv

from benchmark.dataset import DEFAULT_ROOT, digest, load_fixtures, load_manifest
from benchmark.schemas import BenchmarkCase, FIXTURE_NAMES, LogSpan, ManifestEntry
from providers.base import CIDataProvider


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def persist(root: Path, entry: ManifestEntry, workflow, jobs, diff, log_data,
            *, degradation=None) -> BenchmarkCase:
    """Publish a whole case only after all downloads succeed. Never overwrite."""
    cases = Path(root) / "cases"
    cases.mkdir(parents=True, exist_ok=True)
    destination = cases / entry.case_id
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite frozen case: {destination}")
    with tempfile.TemporaryDirectory(prefix=".collect-", dir=cases) as temp:
        staging = Path(temp) / entry.case_id
        folder = staging / "fixtures"
        folder.mkdir(parents=True)
        write_json(folder / "workflow.json", workflow.model_dump(mode="json"))
        write_json(folder / "jobs.json", [j.model_dump(mode="json") for j in jobs])
        write_json(folder / "diff.json", diff.model_dump(mode="json"))
        parts, spans = [], []
        line = 1
        for job_id, content, truncated in log_data:
            if not content.strip():
                raise ValueError(f"Empty job log: {job_id}")
            # Only normalize a missing final newline so concatenated jobs remain separate.
            content = content if content.endswith("\n") else content + "\n"
            count = len(content.splitlines())
            spans.append(LogSpan(job_id=job_id, start_line=line, end_line=line + count - 1,
                                 truncated=truncated))
            parts.append(content)
            line += count
        (folder / "job_logs.txt").write_text("".join(parts), encoding="utf-8")
        case = BenchmarkCase(**entry.model_dump(), run_attempt=workflow.run_attempt,
                             fixture_sha256={n: digest(folder / n) for n in FIXTURE_NAMES},
                             logs=spans, degradation=degradation)
        write_json(staging / "case.json", case.model_dump(mode="json"))
        # rename is local/atomic; final path is not visible during downloads or writes.
        staging.rename(destination)
    return case


async def collect_case(provider: CIDataProvider, entry: ManifestEntry,
                       root: Path = DEFAULT_ROOT) -> BenchmarkCase:
    if entry.source is None:
        raise ValueError("Use build_unknown for derived cases")
    if (Path(root) / "cases" / entry.case_id).exists():
        raise FileExistsError(f"Frozen case already exists: {entry.case_id}")
    source = entry.source
    workflow = await provider.get_workflow_run(source.owner, source.repo, source.run_id)
    if workflow.id != source.run_id or workflow.head_sha != source.head_sha:
        raise ValueError("Workflow ID or head SHA mismatch")
    if workflow.status != "completed" or workflow.conclusion != "failure":
        raise ValueError("Selected run is not a completed failure")
    jobs = await provider.list_workflow_jobs(source.owner, source.repo, source.run_id, workflow.run_attempt)
    if len({j.id for j in jobs}) != len(jobs) or any(j.run_id != source.run_id for j in jobs):
        raise ValueError("Job identity mismatch")
    failed = sorted((j for j in jobs if j.conclusion == "failure"), key=lambda j: j.id)
    if not failed:
        raise ValueError("No failed jobs in selected run")
    logs = []
    for job in failed:
        log = await provider.get_job_logs(source.owner, source.repo, job.id)
        if log.job_id != job.id or log.truncated:
            raise ValueError("Job log identity mismatch or truncated download")
        logs.append((job.id, log.content, log.truncated))
    diff = await provider.get_commit_diff(source.owner, source.repo, source.base_sha, source.head_sha)
    if diff.base_sha != source.base_sha or diff.head_sha != source.head_sha:
        raise ValueError("Commit diff identity mismatch")
    # GitHub compare caps changed files at 300. Do not silently freeze a capped diff.
    if not diff.files or len(diff.files) >= 300 or any(f.patch is None for f in diff.files):
        raise ValueError("Diff is empty or potentially incomplete")
    return persist(root, entry, workflow, jobs, diff, logs)


def build_unknown(entry: ManifestEntry, root: Path = DEFAULT_ROOT) -> BenchmarkCase:
    if entry.derived_from is None:
        raise ValueError("Unknown case requires a source case")
    source = load_fixtures(entry.derived_from, root)
    workflow = source.workflow.model_copy(update={"name": None})
    jobs = [j.model_copy(update={"name": "ci", "steps": []}) for j in source.jobs]
    diff = source.diff.model_copy(update={"files": [], "additions": 0, "deletions": 0})
    logs = [(j.id, "[diagnostic evidence removed]\n", True)
            for j in sorted(jobs, key=lambda j: j.id) if j.conclusion == "failure"]
    return persist(root, entry, workflow, jobs, diff, logs,
                   degradation="remove_diagnostic_evidence")


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--all", action="store_true")
    selection.add_argument("--case-id")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--max-log-bytes", type=int, default=20_000_000)
    args = parser.parse_args()
    manifest = load_manifest(args.root)
    entries = [e for e in manifest.cases if args.all or e.case_id == args.case_id]
    if not entries:
        parser.error("Case ID is not in the manifest")
    load_dotenv()
    from clients.github_client import GitHubClient
    from providers.github_rest import GitHubRESTProvider
    failures = []
    async with GitHubClient(token=os.getenv("GITHUB_TOKEN"), max_log_bytes=args.max_log_bytes) as client:
        provider = GitHubRESTProvider(client)
        for entry in sorted(entries, key=lambda e: e.derived_from is not None):
            try:
                if (args.root / "cases" / entry.case_id).exists():
                    load_fixtures(entry.case_id, args.root)
                    print(f"{entry.case_id}: already frozen; integrity verified")
                    continue
                if entry.source:
                    await collect_case(provider, entry, args.root)
                else:
                    build_unknown(entry, args.root)
                print(f"{entry.case_id}: frozen")
            except Exception as exc:
                # Do not log request headers, tokens, or signed download URLs.
                failures.append(entry.case_id)
                print(f"{entry.case_id}: collection failed ({type(exc).__name__})", flush=True)
                from errors.github import GitHubAuthError, GitHubPermissionError, GitHubTransportError
                if isinstance(exc, (GitHubAuthError, GitHubPermissionError, GitHubTransportError)):
                    print("Stopping: check network and GITHUB_TOKEN before retrying.", flush=True)
                    break
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
