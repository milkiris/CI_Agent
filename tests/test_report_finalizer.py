from models.diagnosis_report import DiagnosisReport

from models.validation import ValidationResult

from investigation.report_finalizer import (
    finalize_report,
    abstain_report,
)


def make_report():

    return DiagnosisReport(
        run_id=100,
        status="diagnosed",
        root_cause_category="code_regression",
        root_cause="Authentication regression",
        evidence_ids=["ev_001"],
    )


def test_valid_report_is_preserved():

    report = make_report()

    validation = ValidationResult(
        valid=True,
    )

    result = finalize_report(
        report,
        validation,
        expected_run_id=100,
    )

    assert result.status == "diagnosed"

    assert result.root_cause == report.root_cause


def test_invalid_report_becomes_abstained():

    report = make_report()

    validation = ValidationResult(
        valid=False,
        errors=["Evidence does not exist"],
    )

    result = finalize_report(
        report,
        validation,
        expected_run_id=100,
    )

    assert result.status == "abstained"
    assert result.root_cause is None
    assert result.evidence_ids == []

    assert "Evidence does not exist" in (
        result.abstain_reason
    )


def test_system_error_becomes_failed():

    report = make_report()

    validation = ValidationResult(
        valid=True,
    )

    result = finalize_report(
        report,
        validation,
        expected_run_id=100,
        system_error="GitHub API timeout",
    )

    assert result.status == "failed"
    assert result.error == "GitHub API timeout"


def test_abstained_report_is_preserved():

    report = abstain_report(
        run_id=100,
        reason="Insufficient evidence",
    )

    validation = ValidationResult(
        valid=True,
    )

    result = finalize_report(
        report,
        validation,
        expected_run_id=100,
    )

    assert result.status == "abstained"
    
    

def test_wrong_run_is_rejected_even_if_validation_says_valid():
    result = finalize_report(make_report(), ValidationResult(valid=True), expected_run_id=999)
    assert result.run_id == 999
    assert result.status == "abstained"


def test_mutated_report_is_revalidated():
    report = make_report()
    report.evidence_ids = []
    result = finalize_report(report, ValidationResult(valid=True), expected_run_id=100)
    assert result.status == "abstained"


def test_conflicting_validation_is_not_accepted():
    result = finalize_report(make_report(), ValidationResult(valid=True, errors=["bad evidence"]), expected_run_id=100)
    assert result.status == "abstained"
