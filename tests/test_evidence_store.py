from errors.evidence import EvidenceIntegrityError

import pytest

from models.evidence_record import EvidenceRecord
from investigation.evidence_store import EvidenceStore


def make_record():
    return EvidenceRecord.create(
        source_type="job_log",
        source_ref="owner/repo/jobs/456",
        content="E AssertionError: failed",
    )


def test_add_and_get():
    store = EvidenceStore()

    evidence = make_record()
    store.add(evidence)

    assert store.get(
        evidence.evidence_id
    ) == evidence


def test_duplicate_evidence():
    store = EvidenceStore()

    first = make_record()
    second = make_record()

    store.add(first)
    store.add(second)

    assert first.evidence_id == second.evidence_id
    assert len(store) == 1


def test_different_content():
    store = EvidenceStore()

    first = make_record()

    second = EvidenceRecord.create(
        source_type="job_log",
        source_ref="owner/repo/jobs/456",
        content="E ValueError: invalid token",
    )

    store.add(first)
    store.add(second)

    assert len(store) == 2


def test_unknown_evidence():
    store = EvidenceStore()

    assert store.get("nonexistent") is None


def test_same_id_with_different_record_rejected():
    store = EvidenceStore()

    first = make_record()
    store.add(first)

    altered = first.model_copy(
        update={"content": "altered evidence"}
    )

    with pytest.raises(EvidenceIntegrityError):
        store.add(altered)
