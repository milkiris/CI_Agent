from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)


from models.diagnosis_status import DiagnosisStatus

RootCauseCategory = Literal[
    "code_regression",
    "environment_failure",
    "dependency_failure",
    "configuration_failure",
    "flaky_test",
    "unknown",
]

Confidence = Literal[
    "high",
    "medium",
    "low",
]


class EvidenceClaim(BaseModel):
    # 模型针对某条证据作出的结构化事实声明	“证据 ev_123 指向 src/auth.py 第 5 行”
    # 来自于模型llm
    model_config = ConfigDict(extra="forbid")

    evidence_id: str

    file_path: str | None = None
    line_number: int | None = Field(
        default=None,
        ge=1,
    )
    exception_type: str | None = None

    match_type: Literal[
        "exact_line",
        "same_file",
    ] | None = None


class DiagnosisReport(BaseModel):
    # 模型最终对外输出的诊断报告	报告构建和收尾流程
    model_config = ConfigDict(extra="forbid")

    run_id: int

    status: DiagnosisStatus

    root_cause_category: RootCauseCategory = "unknown"

    root_cause: str | None = None

    evidence_ids: list[str] = Field(
        default_factory=list
    )

    claims: list[EvidenceClaim] = Field(
        default_factory=list
    )

    suggested_fix: str | None = None

    confidence: Confidence | None = None

    abstain_reason: str | None = None

    error: str | None = None

    @model_validator(mode="after")
    def validate_status(self):
        if any(not value.strip() for value in self.evidence_ids):
            raise ValueError("Evidence IDs cannot be blank")

        if len(self.evidence_ids) != len(
            set(self.evidence_ids)
        ):
            raise ValueError(
                "Duplicate evidence IDs"
            )

        if self.status == "diagnosed":
            if not self.root_cause or not self.root_cause.strip():
                raise ValueError(
                    "Diagnosed report requires root_cause"
                )

            if not self.evidence_ids:
                raise ValueError(
                    "Diagnosed report requires evidence"
                )

            if self.root_cause_category == "unknown":
                raise ValueError(
                    "Diagnosed report requires a known category"
                )

            if self.abstain_reason or self.error:
                raise ValueError(
                    "Diagnosed report cannot contain "
                    "abstain_reason or error"
                )

        else:
            if self.root_cause_category != "unknown":
                raise ValueError(
                    "Non-diagnosed report must use unknown category"
                )

            if any((
                self.root_cause,
                self.suggested_fix,
                self.confidence,
                self.claims,
            )):
                raise ValueError(
                    "Non-diagnosed report cannot contain "
                    "a confirmed diagnosis"
                )

        if self.status == "abstained":
            if not self.abstain_reason or not self.abstain_reason.strip():
                raise ValueError(
                    "Abstained report requires abstain_reason"
                )

            if self.error:
                raise ValueError(
                    "Abstained report cannot contain error"
                )

        if self.status == "failed":
            if not self.error or not self.error.strip():
                raise ValueError(
                    "Failed report requires error"
                )

            if self.abstain_reason:
                raise ValueError(
                    "Failed report cannot contain abstain_reason"
                )

        return self