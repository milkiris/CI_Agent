
from agents.diagnosis_state import DiagnosisState
from investigation.evidence_store import EvidenceStore


def reconcile_evidence(
    state: DiagnosisState,
    store: EvidenceStore,
) -> None:
    """Synchronize State evidence IDs with Store."""

    # Restore evidence IDs missing from State.
    for record in store.list_all():
        state.add_evidence(record.evidence_id)

    # Remove invalid references.
    state.evidence_ids = [
        evidence_id
        for evidence_id in state.evidence_ids
        if store.get(evidence_id) is not None
    ]
