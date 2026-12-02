"""Read frozen inputs separately from evaluator-only answers and provenance."""
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from models.github import CommitDiff, WorkflowJob, WorkflowRun
from benchmark.schemas import (
    BenchmarkCase, EvidenceReference, FIXTURE_NAMES, GroundTruthFile, Manifest,
)

DEFAULT_ROOT = Path(__file__).resolve().parent
FORBIDDEN_KEYS = {"ground_truth", "root_cause", "expected_action", "expected_category",
                  "injected_fault", "suggested_fix", "diagnosis_report", "confirmed_by"}


def read_json(path: Path) -> Any:
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_pairs)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def safe_path(root: Path, relative: str) -> Path:
    path = root / relative
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes dataset: {relative}")
    return path


def check_keys(raw: Any, normalized: Any) -> None:
    """Existing GitHub models ignore extras; frozen files must not silently do so."""
    if isinstance(raw, dict):
        if not isinstance(normalized, dict) or set(raw) - set(normalized):
            raise ValueError("Unexpected fixture JSON fields (possible answer leakage)")
        if set(raw) & FORBIDDEN_KEYS:
            raise ValueError("Answer leakage in fixture JSON")
        for key, value in raw.items():
            check_keys(value, normalized[key])
    elif isinstance(raw, list):
        for a, b in zip(raw, normalized, strict=True):
            check_keys(a, b)


@dataclass(frozen=True)
class FrozenFixtures:
    workflow: WorkflowRun
    jobs: list[WorkflowJob]
    job_logs: str
    diff: CommitDiff


def load_manifest(root: Path = DEFAULT_ROOT) -> Manifest:
    return Manifest.model_validate(read_json(safe_path(Path(root), "cases/manifest.json")))


def load_ground_truth(root: Path = DEFAULT_ROOT) -> GroundTruthFile:
    return GroundTruthFile.model_validate(read_json(safe_path(Path(root), "ground_truth/ground_truth.json")))


def load_case(case_id: str, root: Path = DEFAULT_ROOT) -> BenchmarkCase:
    root = Path(root)
    entries = {e.case_id: e for e in load_manifest(root).cases}
    if case_id not in entries:
        raise ValueError(f"Case is not in manifest: {case_id}")
    case = BenchmarkCase.model_validate(read_json(safe_path(root, f"cases/{case_id}/case.json")))
    entry = entries[case_id]
    if case.case_id != case_id or case.source != entry.source or case.derived_from != entry.derived_from:
        raise ValueError("Case metadata does not match manifest")
    return case


def load_fixtures(case_id: str, root: Path = DEFAULT_ROOT) -> FrozenFixtures:
    """Return only CI inputs; never load or expose ground truth to an agent."""
    root = Path(root)
    case = load_case(case_id, root)
    folder = safe_path(root, f"cases/{case_id}/fixtures")
    if {p.name for p in folder.iterdir()} != set(FIXTURE_NAMES):
        raise ValueError("Fixture directory must contain exactly the four declared files")
    for name in FIXTURE_NAMES:
        if digest(safe_path(root, f"cases/{case_id}/fixtures/{name}")) != case.fixture_sha256[name]:
            raise ValueError(f"Fixture checksum mismatch: {name}")
    workflow_raw = read_json(folder / "workflow.json")
    jobs_raw = read_json(folder / "jobs.json")
    diff_raw = read_json(folder / "diff.json")
    workflow = WorkflowRun.model_validate(workflow_raw)
    jobs = [WorkflowJob.model_validate(j) for j in jobs_raw]
    diff = CommitDiff.model_validate(diff_raw)
    check_keys(workflow_raw, workflow.model_dump())
    check_keys(jobs_raw, [j.model_dump() for j in jobs])
    check_keys(diff_raw, diff.model_dump())
    logs = (folder / "job_logs.txt").read_text(encoding="utf-8")
    # Detect explicit answer annotations, not genuine diagnostic terms in CI logs.
    for text in (logs, json.dumps([workflow_raw, jobs_raw, diff_raw], ensure_ascii=False)):
        if re.search(r"(?i)(?:ground[_ ]truth|expected[_ ](?:action|category)|injected_fault)\s*[:=]", text):
            raise ValueError("Answer annotation leaked into CI input")
    if workflow.status != "completed" or workflow.conclusion != "failure":
        raise ValueError("Benchmark workflow must be a completed failure")
    if workflow.run_attempt != case.run_attempt or diff.head_sha != workflow.head_sha:
        raise ValueError("Workflow attempt or diff SHA mismatch")
    if case.source and (workflow.id != case.source.run_id or workflow.head_sha != case.source.head_sha
                        or diff.base_sha != case.source.base_sha):
        raise ValueError("Fixtures do not match source run")
    if len({j.id for j in jobs}) != len(jobs) or any(j.run_id != workflow.id for j in jobs):
        raise ValueError("Duplicate job or job run mismatch")
    failed = {j.id for j in jobs if j.conclusion == "failure"}
    if not failed or {s.job_id for s in case.logs} != failed:
        raise ValueError("Logs must cover every failed job exactly once")
    next_line = 1
    for span in case.logs:
        if span.start_line != next_line or span.end_line > len(logs.splitlines()):
            raise ValueError("Invalid, overlapping, or missing log spans")
        next_line = span.end_line + 1
        if span.truncated and not case.derived_from:
            raise ValueError("Real frozen logs must not be truncated")
    if next_line != len(logs.splitlines()) + 1:
        raise ValueError("Unmapped lines in log file")
    return FrozenFixtures(workflow, jobs, logs, diff)


def resolve_reference(reference: EvidenceReference, case_id: str, root: Path = DEFAULT_ROOT) -> Any:
    path = safe_path(Path(root), f"cases/{case_id}/fixtures/{reference.file}")
    if digest(path) != reference.sha256:
        raise ValueError("Evidence reference checksum mismatch")
    if reference.pointer is not None:
        value = read_json(path)
        if reference.pointer:
            for token in reference.pointer[1:].split("/"):
                if re.search(r"~(?![01])", token):
                    raise ValueError("Invalid JSON pointer escape")
                token = token.replace("~1", "/").replace("~0", "~")
                if isinstance(value, list):
                    if not re.fullmatch(r"0|[1-9][0-9]*", token):
                        raise ValueError("Invalid JSON array index")
                    value = value[int(token)]
                elif isinstance(value, dict):
                    value = value[token]
                else:
                    raise ValueError("JSON pointer traverses a scalar")
    else:
        lines = path.read_text(encoding="utf-8").splitlines()
        if reference.end_line > len(lines):
            raise ValueError("Evidence line range exceeds file")
        value = "\n".join(lines[reference.start_line - 1:reference.end_line])
    if reference.quote and reference.quote not in (value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)):
        raise ValueError("Evidence quote does not match referenced content")
    return value
