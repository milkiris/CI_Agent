
# scripts/analyze_context.py

from pathlib import Path

from models.github import FailureContext
from services.investigation_service import (
    InvestigationService,
)


def main():

    input_path = Path(
        "artifacts/failure_context.json"
    )

    output_path = Path(
        "artifacts/investigation_context.json"
    )

    context = FailureContext.model_validate_json(
        input_path.read_text(encoding="utf-8")
    )

    service = InvestigationService()

    investigation = service.build(context)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        investigation.model_dump_json(indent=2),
        encoding="utf-8",
    )

    print("[OK] FailureContext loaded")

    print(
        "[OK] Failure signals:",
        len(investigation.failure_signals),
    )

    print(
        "[OK] Evidence matches:",
        len(investigation.evidence_matches),
    )

    print(
        "[OK] Unmatched signals:",
        len(investigation.unmatched_signal_ids),
    )

    print(
        "[OK] InvestigationContext saved:",
        output_path,
    )


if __name__ == "__main__":
    main()
