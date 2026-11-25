import pytest
from pydantic import TypeAdapter, ValidationError

from agents.diagnosis_state import DiagnosisState
from models.diagnosis import DiagnosisDraft
from models.diagnosis_report import DiagnosisReport
from models.diagnosis_status import DiagnosisDraftStatus, InvestigationStatus, DiagnosisStatus


@pytest.mark.parametrize("status_type,expected", [
    (DiagnosisDraftStatus, {"proposed", "abstained", "failed"}),
    (InvestigationStatus, {"investigating", "proposed", "abstained", "failed"}),
    (DiagnosisStatus, {"diagnosed", "abstained", "failed"}),
])
def test_status_contracts(status_type, expected):
    adapter = TypeAdapter(status_type)
    for value in {"investigating", "completed", "proposed", "diagnosed", "abstained", "failed"}:
        if value in expected:
            assert adapter.validate_python(value) == value
        else:
            with pytest.raises(ValidationError):
                adapter.validate_python(value)


def test_state_and_draft_share_proposed_status():
    state = DiagnosisState(run_id=1, status="proposed")
    draft = DiagnosisDraft(run_id=1, status=state.status)
    assert draft.model_dump()["status"] == "proposed"


def test_draft_cannot_be_promoted_by_reusing_status():
    with pytest.raises(ValidationError):
        DiagnosisReport(run_id=1, status="proposed")
    with pytest.raises(ValidationError):
        DiagnosisDraft(run_id=1, status="diagnosed")
