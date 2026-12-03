"""Versioned storage contracts; evidence locations are relative to one case.

JSON evidence uses RFC 6901 pointers; text evidence uses inclusive, 1-based
line ranges. A SHA-256 binds every reference to the exact frozen file bytes.
Ground truth and validation records are evaluator-only data.
"""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

CaseID = Annotated[str, Field(pattern=r"^(code|dep|env|flaky|unknown)_[0-9]{3}$")]
SHA = Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
NonEmpty = Annotated[str, Field(min_length=1, pattern=r"\S")]
FixtureName = Literal["workflow.json", "jobs.json", "job_logs.txt", "diff.json"]
Category = Literal["code_regression", "dependency_failure", "environment_failure",
                   "configuration_failure", "flaky_test", "unknown"]
FIXTURE_NAMES = ("workflow.json", "jobs.json", "job_logs.txt", "diff.json")


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SourceRun(Contract):
    owner: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    repo: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    branch: NonEmpty
    run_id: int = Field(gt=0)
    base_sha: SHA
    head_sha: SHA


class ManifestEntry(Contract):
    case_id: CaseID
    source: SourceRun | None = None
    derived_from: CaseID | None = None

    @model_validator(mode="after")
    def origin(self):
        if (self.source is None) == (self.derived_from is None):
            raise ValueError("Exactly one of source or derived_from is required")
        if self.derived_from == self.case_id:
            raise ValueError("A case cannot derive from itself")
        return self


class Manifest(Contract):
    schema_version: Literal[1] = 1
    cases: list[ManifestEntry] = Field(min_length=1)

    @model_validator(mode="after")
    def unique(self):
        ids = [c.case_id for c in self.cases]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate case IDs")
        for case in self.cases:
            if case.derived_from and not any(
                c.case_id == case.derived_from and c.source for c in self.cases
            ):
                raise ValueError("Derived case must reference a real source case")
        return self


class LogSpan(Contract):
    job_id: int = Field(gt=0)
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    truncated: bool = False

    @model_validator(mode="after")
    def ordered(self):
        if self.end_line < self.start_line:
            raise ValueError("Invalid log line range")
        return self


class BenchmarkCase(ManifestEntry):
    schema_version: Literal[1] = 1
    run_attempt: int = Field(ge=1)
    fixture_sha256: dict[FixtureName, Digest]
    logs: list[LogSpan] = Field(min_length=1)
    degradation: Literal["remove_diagnostic_evidence"] | None = None

    @model_validator(mode="after")
    def complete(self):
        if set(self.fixture_sha256) != set(FIXTURE_NAMES):
            raise ValueError("All four fixture hashes are required")
        if len({s.job_id for s in self.logs}) != len(self.logs):
            raise ValueError("Duplicate log job IDs")
        if bool(self.derived_from) != bool(self.degradation):
            raise ValueError("Derived cases must declare degradation")
        return self


class EvidenceReference(Contract):
    file: FixtureName
    sha256: Digest
    pointer: str | None = None
    start_line: int | None = Field(default=None, ge=1)
    end_line: int | None = Field(default=None, ge=1)
    quote: NonEmpty | None = None

    @model_validator(mode="after")
    def location(self):
        if self.file.endswith(".json"):
            if self.pointer is None or (self.pointer != "" and not self.pointer.startswith("/")):
                raise ValueError("JSON reference requires an RFC 6901 pointer")
            if self.start_line is not None or self.end_line is not None:
                raise ValueError("JSON reference cannot use line numbers")
        elif (self.pointer is not None or self.start_line is None or self.end_line is None
              or self.end_line < self.start_line):
            raise ValueError("Text reference requires an ordered line range")
        return self


class RunVerification(Contract):
    """Observed GitHub run or attempt; URLs are reproducible from source + ID."""
    run_id: int = Field(gt=0)
    run_attempt: int = Field(ge=1)
    head_sha: SHA
    conclusion: Literal["success", "failure"]


class FaultVerification(Contract):
    status: Literal["pending", "verified"] = "pending"
    injected_fault: NonEmpty
    confirmed_by: NonEmpty
    baseline: RunVerification | None = None
    failure: RunVerification | None = None
    recovery: RunVerification | None = None
    recovery_description: str | None = None
    repeat_runs: list[RunVerification] = Field(default_factory=list)
    evidence: list[EvidenceReference] = Field(default_factory=list)
    missing: list[NonEmpty] = Field(default_factory=list)

    @model_validator(mode="after")
    def verified(self):
        if self.status == "verified":
            if not (self.baseline and self.failure and self.recovery and self.evidence
                    and self.recovery_description and self.recovery_description.strip()):
                raise ValueError("Verified faults require baseline, failure, recovery and evidence")
            if self.baseline.conclusion != "success" or self.failure.conclusion != "failure" \
                    or self.recovery.conclusion != "success" or self.missing:
                raise ValueError("Verification outcomes are incomplete or inconsistent")
        return self


class GroundTruth(Contract):
    case_id: CaseID
    expected_action: Literal["diagnose", "abstain"]
    category: Category
    root_cause: NonEmpty | None = None
    abstain_reason: NonEmpty | None = None
    verification: FaultVerification | None = None
    evidence: list[EvidenceReference] = Field(default_factory=list)
    acceptable_evidence: list[EvidenceReference] = Field(default_factory=list)
    evidence_alternatives: list[list[EvidenceReference]] = Field(default_factory=list)
    causal_file: str | None = None
    causal_lines: list[int] = Field(default_factory=list)
    failure_mechanism: str | None = None
    status: Literal["pending", "verified"] = "pending"

    @model_validator(mode="after")
    def consistent(self):
        if self.expected_action == "abstain":
            if self.category != "unknown" or self.root_cause or not self.abstain_reason:
                raise ValueError("Abstention requires unknown category and a reason only")
            if self.verification is not None:
                raise ValueError("Degraded cases do not claim a new fault experiment")
        elif self.category == "unknown" or not self.root_cause or not self.verification or self.abstain_reason:
            raise ValueError("Diagnosis requires a known cause and fault verification")
        if self.status == "verified":
            if not self.evidence:
                raise ValueError("Verified ground truth requires evidence")
            if self.expected_action == "diagnose" and self.verification.status != "verified":
                raise ValueError("Fault validation is still pending")
            if self.category == "flaky_test":
                runs = self.verification.repeat_runs
                if {r.conclusion for r in runs} != {"success", "failure"} or \
                        len({r.head_sha for r in runs}) != 1:
                    raise ValueError("Flakiness requires success and failure at the same SHA")
        return self


class GroundTruthFile(Contract):
    schema_version: Literal[1] = 1
    cases: list[GroundTruth]

    @model_validator(mode="after")
    def unique(self):
        if len({c.case_id for c in self.cases}) != len(self.cases):
            raise ValueError("Duplicate ground truth case IDs")
        return self
