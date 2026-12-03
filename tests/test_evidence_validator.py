import json
from models.evidence_record import EvidenceRecord
from unittest.mock import Mock

import pytest

from models.diagnosis_report import (
    DiagnosisReport,
    EvidenceClaim,
)

from investigation.evidence_validator import (
    EvidenceValidator,
)

@pytest.fixture
def validator():
    return EvidenceValidator()


@pytest.fixture
def store():

    record = EvidenceRecord(
        evidence_id="ev_001",
        run_id=100,
        head_sha="abc123",
        source_type="evidence_match",
        source_ref="commit:abc123",
        content=json.dumps({
            "file_path": "src/auth.py",
            "line_number": 85,
            "match_type": "same_file",
        }),
    )

    records = {
        "ev_001": record,
    }

    mock_store = Mock()

    mock_store.get.side_effect = records.get

    mock_store.list_all.return_value = [
        record
    ]

    return mock_store


@pytest.fixture
def report():

    return DiagnosisReport(
        run_id=100,
        status="diagnosed",
        root_cause_category="code_regression",
        root_cause="Possible authentication regression",
        evidence_ids=["ev_001"],
        claims=[
            EvidenceClaim(
                evidence_id="ev_001",
                file_path="src/auth.py",
                line_number=85,
                match_type="same_file",
            )
        ],
    )


def test_valid_evidence(
    validator,
    store,
    report,
):

    result = validator.validate(
        report,
        store,
        expected_run_id=100,
        expected_head_sha="abc123",
    )

    assert result.valid is True
    assert result.errors == []


def test_unknown_evidence_id(
    validator,
    store,
    report,
):

    report.evidence_ids = ["ev_999"]
    report.claims = []

    result = validator.validate(
        report,
        store,
        expected_run_id=100,
        expected_head_sha="abc123",
    )

    assert result.valid is False

    assert any(
        "does not exist" in error
        for error in result.errors
    )

def test_cross_workflow_evidence(
    validator,
    store,
    report,
):

    record = store.get("ev_001")

    record.run_id = 999

    result = validator.validate(
        report,
        store,
        expected_run_id=100,
    )

    assert result.valid is False

    assert any(
        "different workflow" in error
        for error in result.errors
    )


def test_cross_commit_evidence(
    validator,
    store,
    report,
):

    result = validator.validate(
        report,
        store,
        expected_run_id=100,
        expected_head_sha="wrong_commit",
    )

    assert result.valid is False

    assert any(
        "different commit" in error
        for error in result.errors
    )

@pytest.mark.parametrize(
    "field, wrong_value",
    [
        ("file_path", "src/database.py"),
        ("line_number", 999),
        ("match_type", "exact_line"),
    ],
)
def test_inconsistent_claim(
    validator,
    store,
    report,
    field,
    wrong_value,
):

    setattr(
        report.claims[0],
        field,
        wrong_value,
    )

    result = validator.validate(
        report,
        store,
        expected_run_id=100,
        expected_head_sha="abc123",
    )

    assert result.valid is False

    assert any(
        f"{field} mismatch" in error
        for error in result.errors
    )


def test_missing_source_reference(
    validator,
    store,
    report,
):

    record = store.get("ev_001")
    record.source_ref = ""

    result = validator.validate(
        report,
        store,
        expected_run_id=100,
    )

    assert result.valid is False


def test_unlisted_claim_evidence(
    validator,
    store,
    report,
):

    report.claims[0].evidence_id = "ev_002"

    result = validator.validate(
        report,
        store,
        expected_run_id=100,
    )

    assert result.valid is False

    assert any(
        "unlisted evidence" in error
        for error in result.errors
    )




def test_unscoped_real_record_is_rejected(validator, store, report):
    store.get("ev_001").run_id = None
    result = validator.validate(report, store, expected_run_id=100)
    assert not result.valid


def test_plain_text_cannot_support_structured_claim(validator, store, report):
    store.get("ev_001").content = "plain log"
    result = validator.validate(report, store, expected_run_id=100)
    assert not result.valid
    assert "structured facts" in result.errors[0]


def test_truncated_evidence_emits_warning(validator, store, report):
    store.get("ev_001").truncated = True
    result = validator.validate(report, store, expected_run_id=100)
    assert result.valid
    assert any("truncated" in warning for warning in result.warnings)


@pytest.mark.parametrize('content', [
    {'files': [{'filename': '.github/workflows/pytest.yml', 'patch': '@@ -21 +21 @@\n-old\n+new'}]},
    {'id': 123, 'steps': []},
    'plain log',
])
def test_empty_claim_warns_without_false_rejection(validator, store, report, content):
    store.get('ev_001').content = json.dumps(content)
    report.claims = [EvidenceClaim(evidence_id='ev_001')]
    result = validator.validate(report, store, expected_run_id=100)
    assert result.valid
    assert any('empty claim' in w and 'not checked' in w for w in result.warnings)


def test_empty_claim_still_checks_reference(validator, store, report):
    report.claims = [EvidenceClaim(evidence_id='missing')]
    assert not validator.validate(report, store, expected_run_id=100).valid


def test_empty_claim_does_not_hide_wrong_claim(validator, store, report):
    report.claims = [EvidenceClaim(evidence_id='ev_001'), EvidenceClaim(evidence_id='ev_001', file_path='wrong.py')]
    result = validator.validate(report, store, expected_run_id=100)
    assert not result.valid
    assert any('empty claim' in w for w in result.warnings)
