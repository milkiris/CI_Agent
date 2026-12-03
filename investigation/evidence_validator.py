from collections.abc import Mapping
import json
import re

from pydantic import ValidationError

from models.diagnosis_report import (
    DiagnosisReport,
    EvidenceClaim,
)
from models.validation import ValidationResult

from investigation.evidence_store import EvidenceStore


class EvidenceValidator:

    def validate(
        self,
        report: DiagnosisReport | dict,
        store: EvidenceStore,
        *,
        expected_run_id: int,
        expected_head_sha: str | None = None,
    ) -> ValidationResult:

        errors: list[str] = []
        warnings: list[str] = []

        # Level 1: Schema validation
        try:
            data = (
                report.model_dump()
                if isinstance(report, DiagnosisReport)
                else report
            )

            report = DiagnosisReport.model_validate(data)

        except ValidationError as exc:
            return ValidationResult(
                valid=False,
                errors=[f"Invalid report schema: {exc}"],
            )

        # Check report scope
        if report.run_id != expected_run_id:
            errors.append(
                "Report belongs to a different workflow run"
            )

        # Level 2: Evidence reference validation
        records = {}

        for evidence_id in report.evidence_ids:

            record = store.get(evidence_id)

            if record is None:
                errors.append(
                    f"Evidence {evidence_id} does not exist"
                )
                continue

            if record.run_id != expected_run_id:
                errors.append(
                    f"Evidence {evidence_id} belongs "
                    "to a different workflow run"
                )
                continue

            if (
                expected_head_sha is not None
                and record.head_sha != expected_head_sha
            ):
                errors.append(
                    f"Evidence {evidence_id} belongs "
                    "to a different commit"
                )
                continue

            if record.truncated:
                warnings.append(f"Evidence {evidence_id} is truncated")

            if not record.source_ref:
                errors.append(
                    f"Evidence {evidence_id} has no source"
                )
                continue

            records[evidence_id] = record

        # Level 3: Evidence consistency
        for claim in report.claims:

            if claim.evidence_id not in report.evidence_ids:
                errors.append(
                    f"Claim references unlisted evidence: "
                    f"{claim.evidence_id}"
                )
                continue

            record = records.get(claim.evidence_id)

            if record is None:
                continue

            if not self._has_facts(claim):
                warnings.append(f"Evidence {claim.evidence_id}: empty claim; factual consistency was not checked")
                continue

            errors.extend(
                self._validate_claim(claim, record.content)
            )

        if (
            report.status == "diagnosed"
            and not report.claims
        ):
            warnings.append(
                "No structured claims were provided; "
                "factual consistency was not checked"
            )

        return ValidationResult(
            valid=not errors,
            errors=errors,
            warnings=warnings,
        )

    @staticmethod
    def _has_facts(claim: EvidenceClaim) -> bool:
        return any(getattr(claim, field) is not None for field in
                   ("file_path", "line_number", "exception_type", "match_type"))

    def _validate_claim(
        self,
        claim: EvidenceClaim,
        content,
    ) -> list[str]:

        errors: list[str] = []
        if not self._has_facts(claim):
            return errors

        if hasattr(content, "model_dump"):
            content = content.model_dump()

        if isinstance(content, str):
            try:
                content = json.loads(content)
            except (ValueError, TypeError):
                pass

        if not isinstance(content, Mapping):
            return [
                f"Evidence {claim.evidence_id} "
                "does not contain structured facts"
            ]

        if isinstance(content.get("files"), list):
            candidates = [f for f in content["files"] if isinstance(f, Mapping)
                          and f.get("filename") == claim.file_path]
            if len(candidates) != 1:
                return [f"Evidence {claim.evidence_id}: diff file_path mismatch or ambiguous"]
            lines = set()
            current = None
            for line in (candidates[0].get("patch") or "").splitlines():
                hunk = re.match(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@", line)
                if hunk:
                    current = int(hunk.group(1))
                elif current is not None and line.startswith(("+", " ")):
                    lines.add(current)
                    current += 1
                elif current is not None and not line.startswith(("-", "\\")):
                    current = None
            if claim.line_number is not None and claim.line_number not in lines:
                errors.append(f"Evidence {claim.evidence_id}: line_number not present in new-side diff")
            if claim.exception_type is not None or claim.match_type is not None:
                errors.append(f"Evidence {claim.evidence_id}: diff cannot establish exception_type or match_type")
            return errors

        fields = (
            "file_path",
            "line_number",
            "exception_type",
            "match_type",
        )

        for field in fields:

            claimed_value = getattr(claim, field)

            # LLM did not make this claim
            if claimed_value is None:
                continue

            actual_value = content.get(field)

            if actual_value != claimed_value:
                errors.append(
                    f"Evidence {claim.evidence_id}: "
                    f"{field} mismatch; "
                    f"claimed={claimed_value!r}, "
                    f"actual={actual_value!r}"
                )

        return errors