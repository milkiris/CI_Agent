from pydantic import ValidationError
from models.diagnosis_report import DiagnosisReport
from models.validation import ValidationResult
from models.diagnosis import DiagnosisDraft



def abstain_report(
    run_id: int,
    reason: str,
    evidence_ids: list[str] | None = None,
) -> DiagnosisReport:

    return DiagnosisReport(
        run_id=run_id,
        status="abstained",
        root_cause_category="unknown",
        evidence_ids=evidence_ids or [],
        abstain_reason=reason,
    )


def failed_report(
    run_id: int,
    error: str,
) -> DiagnosisReport:

    return DiagnosisReport(
        run_id=run_id,
        status="failed",
        root_cause_category="unknown",
        error=error,
    )


def finalize_report(
    report: DiagnosisReport,
    validation: ValidationResult,
    *,
    expected_run_id: int,
    system_error: str | None = None,
) -> DiagnosisReport:

    # Priority 1: Unrecoverable system failure
    if system_error is not None:
        return failed_report(
            run_id=expected_run_id,
            error=system_error,
        )

    try:
        report = DiagnosisReport.model_validate(report.model_dump())
    except ValidationError:
        return abstain_report(expected_run_id, "Invalid report schema")

    if report.run_id != expected_run_id:
        return abstain_report(expected_run_id, "Report belongs to a different workflow run")

    # Priority 2: Invalid diagnosis
    if not validation.valid or validation.errors:

        reason = "; ".join(validation.errors)

        return abstain_report(
            run_id=expected_run_id,
            reason=f"Evidence validation failed: {reason}",
        )

    # Priority 3: Return validated report
    return report



def build_report(draft: DiagnosisDraft) -> DiagnosisReport:
    """Convert a draft to a candidate report; evidence validation must follow."""
    if draft.status == "failed":
        return failed_report(draft.run_id, draft.stop_reason or "diagnosis_failed")
    if draft.status == "abstained":
        return abstain_report(draft.run_id, draft.message or draft.stop_reason or "Insufficient evidence")
    return DiagnosisReport(
        run_id=draft.run_id, status="diagnosed",
        root_cause_category=draft.root_cause_category,
        root_cause=draft.root_cause, evidence_ids=draft.evidence_ids,
        claims=draft.claims, suggested_fix=draft.suggested_fix,
        confidence=draft.confidence,
    )
