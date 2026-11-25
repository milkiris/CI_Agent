
from errors.evidence import EvidenceIntegrityError
from models.evidence_record import EvidenceRecord


class EvidenceStore:

    def __init__(self):
        self._records: dict[str, EvidenceRecord] = {}

    def add(
        self,
        evidence: EvidenceRecord,
    ) -> EvidenceRecord:

        existing = self._records.get(
            evidence.evidence_id
        )

        if existing is not None:
            if existing != evidence:
                raise EvidenceIntegrityError(
                    "Evidence ID collision"
                )
            return existing

        self._records[evidence.evidence_id] = evidence

        return evidence

    def get(
        self,
        evidence_id: str,
    ) -> EvidenceRecord | None:

        return self._records.get(evidence_id)

    def list_all(self) -> list[EvidenceRecord]:
        return list(self._records.values())

    def __len__(self) -> int:
        return len(self._records)
