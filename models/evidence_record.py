# models/evidence_record.py

from typing import Literal
import hashlib

from pydantic import BaseModel


EvidenceSource = Literal[
    "workflow",
    "job",
    "job_log",
    "git_diff",
    "stack_trace",
    "run_history",
    "failure_signal",
    "evidence_match",
]


class EvidenceRecord(BaseModel):
    evidence_id: str
    source_type: EvidenceSource
    source_ref: str
    content: str

    truncated: bool = False

    @classmethod
    def create(
        cls,
        source_type: EvidenceSource,
        source_ref: str,
        content: str,
        truncated: bool = False,
    ) -> "EvidenceRecord":

        payload = (
            f"{source_type}\0{source_ref}\0"
            f"{content}\0{truncated}"
        )

        digest = hashlib.sha256(
            payload.encode("utf-8")
        ).hexdigest()

        return cls(
            evidence_id=f"ev_{digest[:16]}",
            source_type=source_type,
            source_ref=source_ref,
            content=content,
            truncated=truncated,
        )
