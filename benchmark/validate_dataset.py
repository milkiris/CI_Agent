"""python -m benchmark.validate_dataset [--allow-pending]"""
import argparse
from pathlib import Path

from benchmark.dataset import DEFAULT_ROOT, load_case, load_fixtures, load_ground_truth, load_manifest, resolve_reference


def validate_dataset(root: Path = DEFAULT_ROOT, *, allow_pending: bool = False,
                     case_ids: list[str] | None = None) -> list[str]:
    """Validate selected case contents; shared metadata remains globally checked.

    Omitting case_ids preserves full-dataset validation.
    """
    errors = []
    try:
        manifest = load_manifest(root)
        truth = load_ground_truth(root)
    except (ValueError, OSError, TypeError) as exc:
        return [f"Dataset metadata: {exc}"]
    ids = {e.case_id for e in manifest.cases}
    answers = {g.case_id: g for g in truth.cases}
    if ids != set(answers):
        errors.append("Ground truth must correspond one-to-one with manifest cases")
    actual = {p.name for p in (Path(root) / "cases").iterdir() if p.is_dir()}
    if actual - ids:
        errors.append(f"Unregistered case directories: {sorted(actual - ids)}")
    selected = ids if case_ids is None else set(case_ids)
    if not selected:
        errors.append("Select at least one case")
    if selected - ids:
        errors.append(f"Unknown case IDs: {sorted(selected - ids)}")
    for entry in manifest.cases:
        if entry.case_id not in selected:
            continue
        try:
            case = load_case(entry.case_id, root)
            fixtures = load_fixtures(entry.case_id, root)
            gt = answers.get(entry.case_id)
            if gt is None:
                continue
            if gt.status != "verified" and not allow_pending:
                missing = gt.verification.missing if gt.verification else []
                detail = "; missing: " + ", ".join(missing) if missing else ""
                errors.append(f"{entry.case_id}: ground truth verification is pending{detail}")
            if bool(case.derived_from) != (gt.expected_action == "abstain"):
                raise ValueError("Degraded case and abstention answer mismatch")
            refs = list(gt.evidence) + gt.acceptable_evidence
            for alternative in gt.evidence_alternatives:
                if not alternative:
                    raise ValueError("Empty evidence alternative")
                refs.extend(alternative)
            if gt.verification:
                verification = gt.verification
                refs.extend(verification.evidence)
                if verification.failure and (verification.failure.run_id != fixtures.workflow.id
                        or verification.failure.head_sha != fixtures.workflow.head_sha
                        or verification.failure.run_attempt != fixtures.workflow.run_attempt
                        or verification.failure.conclusion != "failure"):
                    raise ValueError("Fault verification does not match frozen failure")
                if verification.baseline and verification.baseline.head_sha != fixtures.diff.base_sha:
                    raise ValueError("Baseline verification SHA does not match diff base")
                if gt.category == "flaky_test" and any(r.head_sha != fixtures.workflow.head_sha
                                                       for r in verification.repeat_runs):
                    raise ValueError("Flaky repeats must use the frozen failure SHA")
            for ref in refs:
                resolve_reference(ref, entry.case_id, root)
            if case.derived_from:
                source = load_fixtures(case.derived_from, root)
                if (fixtures.workflow.id, fixtures.workflow.head_sha, fixtures.workflow.run_attempt) != (
                        source.workflow.id, source.workflow.head_sha, source.workflow.run_attempt):
                    raise ValueError("Derived case source identity mismatch")
                if fixtures.diff.files or fixtures.diff.additions or fixtures.diff.deletions \
                        or fixtures.workflow.name is not None \
                        or any(j.name != "ci" or j.steps for j in fixtures.jobs) \
                        or any(line != "[diagnostic evidence removed]" for line in fixtures.job_logs.splitlines()) \
                        or not all(s.truncated for s in case.logs):
                    raise ValueError("Unknown case retains diagnostic evidence")
        except (ValueError, OSError, TypeError, KeyError, IndexError) as exc:
            errors.append(f"{entry.case_id}: {exc}")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--allow-pending", action="store_true", help="Allow unverified answers; fixtures are still mandatory")
    args = parser.parse_args()
    errors = validate_dataset(args.root, allow_pending=args.allow_pending)
    for error in errors:
        print(error)
    if errors:
        return 1
    print("Dataset valid" + (" (pending answers permitted)" if args.allow_pending else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
