"""Synthetic unit-test data only; never used as production benchmark fixtures."""
import json
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from benchmark.dataset import digest, load_fixtures, read_json, resolve_reference
from benchmark.schemas import EvidenceReference, GroundTruth, Manifest, ManifestEntry
from benchmark.validate_dataset import validate_dataset
from models.github import CommitDiff, ChangedFile, JobLogs, WorkflowJob, WorkflowRun
from scripts.collect_fixtures import build_unknown, collect_case, write_json


@pytest.fixture
def entry():
    return ManifestEntry(case_id="code_001", source=dict(owner="test", repo="repo",
        branch="experiment/001", run_id=123, base_sha="a" * 40, head_sha="b" * 40))


@pytest.fixture
def provider():
    fake = AsyncMock()
    fake.get_workflow_run.return_value = WorkflowRun(id=123, name="CI", event="push",
        status="completed", conclusion="failure", head_sha="b" * 40, run_attempt=2)
    fake.list_workflow_jobs.return_value = [WorkflowJob(id=456, run_id=123, name="pytest",
        status="completed", conclusion="failure")]
    fake.get_job_logs.return_value = JobLogs(job_id=456, content="FAILED test_math\nAssertionError\n")
    fake.get_commit_diff.return_value = CommitDiff(base_sha="a" * 40, head_sha="b" * 40,
        files=[ChangedFile(filename="src/math.py", status="modified", patch="-return 1\n+return 2")])
    return fake


@pytest.fixture
async def dataset(tmp_path, entry, provider):
    (tmp_path / "cases").mkdir()
    (tmp_path / "ground_truth").mkdir()
    write_json(tmp_path / "cases/manifest.json", Manifest(cases=[entry]).model_dump())
    case = await collect_case(provider, entry, tmp_path)
    ref = dict(file="job_logs.txt", sha256=case.fixture_sha256["job_logs.txt"], start_line=1, end_line=2)
    run = dict(run_id=123, run_attempt=2, head_sha="b" * 40, conclusion="failure")
    truth = GroundTruth(case_id="code_001", expected_action="diagnose", category="code_regression",
        root_cause="User-confirmed test fault", status="verified", evidence=[ref], verification=dict(
            status="verified", injected_fault="User-confirmed test fault", confirmed_by="test-user",
            baseline=dict(run_id=100, run_attempt=1, head_sha="a" * 40, conclusion="success"),
            failure=run, recovery=dict(run_id=124, run_attempt=1, head_sha="a" * 40, conclusion="success"),
            recovery_description="Reverted fault and reran tests", evidence=[ref]))
    write_json(tmp_path / "ground_truth/ground_truth.json", dict(schema_version=1, cases=[truth.model_dump()]))
    return tmp_path


def update_json(path, change):
    value = read_json(path)
    change(value)
    write_json(path, value)


def rehash(root, name):
    update_json(root / "cases/code_001/case.json", lambda c: c["fixture_sha256"].update(
        {name: digest(root / "cases/code_001/fixtures" / name)}))


async def test_roundtrip_and_attempt_pinning(dataset, provider):
    assert validate_dataset(dataset) == []
    provider.list_workflow_jobs.assert_awaited_once_with("test", "repo", 123, 2)
    fixtures = load_fixtures("code_001", dataset)
    assert fixtures.workflow.id == 123
    assert not hasattr(fixtures, "root_cause")
    assert not hasattr(fixtures, "case_id")


async def test_collection_does_not_overwrite(dataset, entry, provider):
    with pytest.raises(FileExistsError):
        await collect_case(provider, entry, dataset)


@pytest.mark.parametrize("problem", ["workflow", "job", "log", "truncated", "diff", "empty"])
async def test_bad_provider_data_never_publishes(tmp_path, entry, provider, problem):
    if problem == "workflow":
        provider.get_workflow_run.return_value.head_sha = "c" * 40
    elif problem == "job":
        provider.list_workflow_jobs.return_value[0].run_id = 999
    elif problem == "log":
        provider.get_job_logs.return_value.job_id = 999
    elif problem == "truncated":
        provider.get_job_logs.return_value.truncated = True
    elif problem == "diff":
        provider.get_commit_diff.return_value.base_sha = "c" * 40
    else:
        provider.get_job_logs.return_value.content = ""
    with pytest.raises(ValueError):
        await collect_case(provider, entry, tmp_path)
    assert not (tmp_path / "cases/code_001").exists()


@pytest.mark.parametrize("mutation,expected", [
    ("duplicate", "Duplicate case"), ("missing", "No such file"),
    ("tamper", "checksum"), ("extra", "four declared"),
    ("truth", "one-to-one"), ("leak", "leakage"),
    ("reference", "line range"), ("pending", "pending"),
    ("job", "job run mismatch"), ("span", "log spans"),
])
async def test_validator_rejects_bad_dataset(dataset, mutation, expected):
    case_dir = dataset / "cases/code_001"
    truth = dataset / "ground_truth/ground_truth.json"
    if mutation == "duplicate":
        update_json(dataset / "cases/manifest.json", lambda x: x["cases"].append(x["cases"][0]))
    elif mutation == "missing":
        (case_dir / "case.json").unlink()
    elif mutation == "tamper":
        (case_dir / "fixtures/job_logs.txt").write_text("changed")
    elif mutation == "extra":
        (case_dir / "fixtures/answer.json").write_text("{}")
    elif mutation == "truth":
        update_json(truth, lambda x: x.update(cases=[]))
    elif mutation == "leak":
        update_json(case_dir / "fixtures/workflow.json", lambda x: x.update(root_cause="answer"))
        rehash(dataset, "workflow.json")
    elif mutation == "reference":
        update_json(truth, lambda x: x["cases"][0]["evidence"][0].update(end_line=999))
    elif mutation == "pending":
        update_json(truth, lambda x: x["cases"][0].update(status="pending"))
        assert validate_dataset(dataset, allow_pending=True) == []
    elif mutation == "job":
        update_json(case_dir / "fixtures/jobs.json", lambda x: x[0].update(run_id=999))
        rehash(dataset, "jobs.json")
    elif mutation == "span":
        update_json(case_dir / "case.json", lambda x: x["logs"][0].update(start_line=2))
    assert any(expected in error for error in validate_dataset(dataset))


async def test_unknown_removes_all_diagnostic_content(dataset):
    entry = ManifestEntry(case_id="unknown_001", derived_from="code_001")
    update_json(dataset / "cases/manifest.json", lambda x: x["cases"].append(entry.model_dump()))
    before = (dataset / "cases/code_001/fixtures/job_logs.txt").read_bytes()
    case = build_unknown(entry, dataset)
    fixtures = load_fixtures("unknown_001", dataset)
    assert fixtures.diff.files == []
    assert fixtures.workflow.name is None
    assert fixtures.job_logs == "[diagnostic evidence removed]\n"
    assert (dataset / "cases/code_001/fixtures/job_logs.txt").read_bytes() == before
    gt = GroundTruth(case_id="unknown_001", expected_action="abstain", category="unknown",
        abstain_reason="Diagnostic evidence removed", status="verified", evidence=[dict(
            file="diff.json", sha256=case.fixture_sha256["diff.json"], pointer="/files")])
    update_json(dataset / "ground_truth/ground_truth.json", lambda x: x["cases"].append(gt.model_dump()))
    assert validate_dataset(dataset) == []


async def test_reference_json_pointer_and_quote(dataset):
    path = dataset / "cases/code_001/fixtures/diff.json"
    ref = EvidenceReference(file="diff.json", sha256=digest(path), pointer="/files/0/filename", quote="math.py")
    assert resolve_reference(ref, "code_001", dataset) == "src/math.py"
    for pointer in ("/files/-1", "/files/01", "/files/~2", "/files/0/filename/x"):
        with pytest.raises((ValueError, KeyError)):
            resolve_reference(ref.model_copy(update={"pointer": pointer}), "code_001", dataset)


async def test_symlink_escape(dataset, tmp_path):
    path = dataset / "cases/code_001/fixtures/job_logs.txt"
    outside = tmp_path.parent / f"outside-{tmp_path.name}.txt"
    outside.write_bytes(path.read_bytes())
    path.unlink()
    path.symlink_to(outside)
    try:
        assert any("escapes" in e for e in validate_dataset(dataset))
    finally:
        outside.unlink()


def test_schema_rejects_duplicate_keys_and_invalid_references(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"a": 1, "a": 2}')
    with pytest.raises(ValueError, match="Duplicate JSON"):
        read_json(path)
    with pytest.raises(ValidationError):
        EvidenceReference(file="../answer.json", sha256="a" * 64, pointer="")
    with pytest.raises(ValidationError):
        EvidenceReference(file="job_logs.txt", sha256="a" * 64, start_line=3, end_line=1)


async def test_flaky_requires_same_sha_success_and_failure(dataset):
    gt = read_json(dataset / "ground_truth/ground_truth.json")["cases"][0]
    gt["category"] = "flaky_test"
    with pytest.raises(ValidationError, match="Flakiness"):
        GroundTruth.model_validate(gt)


async def test_pending_reports_missing_experiments(dataset):
    update_json(dataset / "ground_truth/ground_truth.json", lambda x: x["cases"][0].update(
        status="pending", verification={
            **x["cases"][0]["verification"], "status": "pending",
            "baseline": None, "recovery": None,
            "missing": ["baseline passing run", "recovery test result"],
        }))
    errors = validate_dataset(dataset)
    assert len(errors) == 1
    assert "baseline passing run, recovery test result" in errors[0]
    assert validate_dataset(dataset, allow_pending=True) == []


async def test_multi_job_logs_have_stable_separate_ranges(tmp_path, entry, provider):
    provider.list_workflow_jobs.return_value.append(WorkflowJob(id=457, run_id=123,
        name="pytest second", status="completed", conclusion="failure"))
    provider.get_job_logs.side_effect = [JobLogs(job_id=456, content="one"), JobLogs(job_id=457, content="two\nthree\n")]
    case = await collect_case(provider, entry, tmp_path)
    assert [(s.start_line, s.end_line) for s in case.logs] == [(1, 1), (2, 3)]
