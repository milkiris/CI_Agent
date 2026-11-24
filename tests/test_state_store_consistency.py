
from agents.diagnosis_state import DiagnosisState
from models.evidence_record import EvidenceRecord
from investigation.evidence_store import EvidenceStore
from investigation.evidence_reconciler import reconcile_evidence


def test_state_store_recovery():

    store = EvidenceStore()
    state = DiagnosisState(run_id=123)

    record = EvidenceRecord.create(
        source_type="job_log",
        source_ref="owner/repo/jobs/456",
        content="E AssertionError",
    )

    # Simulate: Store succeeds, State update is missed.
    store.add(record)

    assert state.evidence_ids == []

    # Recover State.
    reconcile_evidence(state, store)

    assert state.evidence_ids == [
        record.evidence_id
    ]

    assert store.get(record.evidence_id) is not None
