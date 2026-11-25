import pytest

from pydantic import ValidationError

from models.diagnosis_report import DiagnosisReport


def test_valid_diagnosed_report():

    report = DiagnosisReport(
        run_id=100,
        status="diagnosed",
        root_cause_category="code_regression",
        root_cause="Authentication regression",
        evidence_ids=["ev_001"],
    )

    assert report.status == "diagnosed"


def test_diagnosed_without_evidence():

    with pytest.raises(ValidationError):

        DiagnosisReport(
            run_id=100,
            status="diagnosed",
            root_cause_category="code_regression",
            root_cause="Authentication regression",
        )


def test_diagnosed_without_root_cause():

    with pytest.raises(ValidationError):

        DiagnosisReport(
            run_id=100,
            status="diagnosed",
            root_cause_category="code_regression",
            evidence_ids=["ev_001"],
        )


def test_valid_abstained_report():

    report = DiagnosisReport(
        run_id=100,
        status="abstained",
        abstain_reason="Insufficient evidence",
    )

    assert report.status == "abstained"
    assert report.root_cause is None


def test_abstained_without_reason():

    with pytest.raises(ValidationError):

        DiagnosisReport(
            run_id=100,
            status="abstained",
        )


def test_failed_without_error():

    with pytest.raises(ValidationError):

        DiagnosisReport(
            run_id=100,
            status="failed",
        )

@pytest.mark.parametrize("status,field", [("abstained", "abstain_reason"), ("failed", "error")])
def test_blank_reason_is_invalid(status, field):
    with pytest.raises(ValidationError):
        DiagnosisReport(run_id=100, status=status, **{field: "  "})
