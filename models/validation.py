from pydantic import BaseModel, Field


class ValidationResult(BaseModel):
    # 报告与证据检查的结果，由 EvidenceValidator 等创建或者更新
    valid: bool

    errors: list[str] = Field(
        default_factory=list
    )

    warnings: list[str] = Field(
        default_factory=list
    )