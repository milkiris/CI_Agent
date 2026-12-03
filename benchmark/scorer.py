"""Deterministic evaluator. Ground truth never enters the agent context."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from pydantic import BaseModel, Field, ValidationError
from benchmark.dataset import DEFAULT_ROOT, load_case, load_fixtures, load_ground_truth, resolve_reference, read_json
from benchmark.schemas import GroundTruth
from models.diagnosis_report import DiagnosisReport
from models.evidence_record import EvidenceRecord


class CaseScore(BaseModel):
    case_id: str
    category: str
    expected_action: str
    predicted_status: str = 'failed'
    root_cause_correct: bool = False  # Category only, not complete causal correctness.
    status_correct: bool = False
    evidence_precision: float = 0
    evidence_recall: float = 0
    evidence_f1: float = 0
    execution_success: bool = False
    invalid_evidence_ids: list[str] = Field(default_factory=list)
    unsupported_evidence_ids: list[str] = Field(default_factory=list)
    evidence_applicable: bool = True
    tool_call_attempts: int = 0
    blocked_duplicate_tool_calls: int = 0
    tool_calls: int = 0
    latency_ms: float = 0
    unnecessary_tool_calls: int = 0


class BenchmarkScorer:
    def __init__(self, root=DEFAULT_ROOT):
        self.root = Path(root)

    def score(self, prediction, truth: GroundTruth, source_evidence: dict) -> CaseScore:
        fixtures = load_fixtures(truth.case_id, self.root)
        case = load_case(truth.case_id, self.root)
        chains = [truth.evidence] + truth.evidence_alternatives
        refs = truth.evidence + truth.acceptable_evidence + [r for chain in truth.evidence_alternatives for r in chain]
        # Invalid truth is a dataset error, never a zero score.
        values = {r.model_dump_json(): resolve_reference(r, truth.case_id, self.root) for r in refs}
        score = CaseScore(case_id=truth.case_id, category=truth.category, expected_action=truth.expected_action, evidence_applicable=truth.expected_action == "diagnose")
        try:
            report = DiagnosisReport.model_validate(prediction)
        except (ValidationError, TypeError):
            return score
        if report.run_id != fixtures.workflow.id:
            return score
        score.predicted_status = report.status
        score.execution_success = report.status != 'failed'
        score.status_correct = score.execution_success and report.status == {'diagnose': 'diagnosed', 'abstain': 'abstained'}[truth.expected_action]
        score.root_cause_correct = report.status == 'diagnosed' and report.root_cause_category == truth.category
        if not score.execution_success:
            return score
        # Reproduce parser output from frozen logs to authenticate derived signals.
        from parsers.pytest_parser import PytestLogParser
        signals = {}
        for span in case.logs:
            raw = '\n'.join(fixtures.job_logs.splitlines()[span.start_line - 1:span.end_line])
            for signal in PytestLogParser().parse(job_id=span.job_id, content=raw, truncated=span.truncated):
                signals[f'job/{span.job_id}/signal/{signal.signal_id}'] = (signal, span)
        hits, relevant = set(), 0
        for eid in report.evidence_ids:
            try:
                record = EvidenceRecord.model_validate(source_evidence[eid])
                recreated = EvidenceRecord.create(**record.model_dump(exclude={'evidence_id'}))
                if recreated != record or record.evidence_id != eid or record.run_id != report.run_id or record.head_sha != fixtures.workflow.head_sha:
                    raise ValueError('Evidence identity mismatch')
                matched = []
                if record.source_type not in {'job_log', 'git_diff', 'failure_signal', 'workflow', 'job'}:
                    score.unsupported_evidence_ids.append(eid)
                    continue
                if record.source_type == 'failure_signal':
                    signal, span = signals[record.source_ref]
                    if json.loads(record.content) != signal.model_dump() or record.truncated != signal.source_truncated:
                        raise ValueError('Derived signal differs from frozen logs')
                for ref in refs:
                    value = values[ref.model_dump_json()]
                    if ref.file == 'job_logs.txt' and record.source_type == 'job_log':
                        for span in case.logs:
                            raw = '\n'.join(fixtures.job_logs.splitlines()[span.start_line - 1:span.end_line])
                            if (record.source_ref.endswith(f'/jobs/{span.job_id}/logs') and
                                record.content.rstrip('\n') == raw and
                                span.start_line <= ref.start_line <= ref.end_line <= span.end_line):
                                matched.append(ref.model_dump_json())
                    elif ref.file == 'job_logs.txt' and record.source_type == 'failure_signal':
                        # Only credit a reference whose complete selected text is in this signal.
                        if span.start_line <= ref.start_line <= ref.end_line <= span.end_line and PytestLogParser().normalize(str(value)).strip() in signal.raw_excerpt:
                            matched.append(ref.model_dump_json())
                    elif (ref.file == 'workflow.json' and record.source_type == 'workflow') or (ref.file == 'jobs.json' and record.source_type == 'job'):
                        expected = fixtures.workflow.model_dump() if record.source_type == 'workflow' else next((j.model_dump() for j in fixtures.jobs if record.source_ref.endswith(f'/jobs/{j.id}')), None)
                        if expected is not None and json.loads(record.content) == expected:
                            if record.source_type == 'workflow' and record.source_ref.endswith(f'/runs/{fixtures.workflow.id}'):
                                matched.append(ref.model_dump_json())
                            elif record.source_type == 'job' and ref.pointer and ref.pointer.split('/')[1].isdigit() and fixtures.jobs[int(ref.pointer.split('/')[1])].id == expected['id']:
                                matched.append(ref.model_dump_json())
                    elif ref.file == 'diff.json'  and record.source_type == 'git_diff':
                        data = json.loads(record.content)
                        if not record.source_ref.endswith(f'/compare/{fixtures.diff.base_sha}...{fixtures.diff.head_sha}'):
                            continue
                        expected = fixtures.diff.model_dump()
                        if data.get('base_sha') != expected['base_sha'] or data.get('head_sha') != expected['head_sha']:
                            continue
                        # Resolve the same stable pointer in the collected diff; no quote-only matching.
                        current, frozen = data, expected
                        for token in ref.pointer.strip('/').split('/') if ref.pointer else []:
                            token = token.replace('~1', '/').replace('~0', '~')
                            current = current[int(token)] if isinstance(current, list) else current[token]
                            frozen = frozen[int(token)] if isinstance(frozen, list) else frozen[token]
                        if current == frozen == value:
                            matched.append(ref.model_dump_json())
                hits.update(matched)
                relevant += bool(matched)
            except (KeyError, ValueError, TypeError, IndexError):
                score.invalid_evidence_ids.append(eid)
        score.evidence_precision = relevant / (len(report.evidence_ids) - len(score.unsupported_evidence_ids)) if len(report.evidence_ids) > len(score.unsupported_evidence_ids) else 0
        score.evidence_recall = max((len(hits & {r.model_dump_json() for r in chain}) / len({r.model_dump_json() for r in chain}) for chain in chains if chain), default=0)
        p, r = score.evidence_precision, score.evidence_recall
        score.evidence_f1 = 2*p*r/(p+r) if p+r else 0
        return score


def summarize(scores):
    def metrics(rows):
        diagnosed = [r for r in rows if r.predicted_status == 'diagnosed']
        required = [r for r in rows if r.expected_action == 'diagnose']
        evidence_rows = [r for r in rows if r.evidence_applicable]
        def evidence_mean(field):
            return mean(getattr(r, field) for r in evidence_rows) if evidence_rows else None
        latencies = sorted(r.latency_ms for r in rows)
        return dict(total_cases=len(rows), overall_correct_diagnosis_rate=sum(r.root_cause_correct for r in required)/len(required) if required else None,
            selective_accuracy=sum(r.root_cause_correct for r in diagnosed)/len(diagnosed) if diagnosed else None,
            diagnosis_coverage=len([r for r in required if r.predicted_status == 'diagnosed'])/len(required) if required else None,
            status_accuracy=mean(r.status_correct for r in rows), execution_reliability=mean(r.execution_success for r in rows),
            evidence_evaluated_cases=len(evidence_rows), evidence_precision=evidence_mean("evidence_precision"), evidence_recall=evidence_mean("evidence_recall"), evidence_f1=evidence_mean("evidence_f1"),
            avg_tool_call_attempts=mean(r.tool_call_attempts for r in rows), blocked_duplicate_tool_calls=sum(r.blocked_duplicate_tool_calls for r in rows),
            avg_tool_calls=mean(r.tool_calls for r in rows), avg_unnecessary_tool_calls=mean(r.unnecessary_tool_calls for r in rows),
            latency_p50_ms=latencies[math.ceil(len(rows)*.5)-1], latency_p95_ms=latencies[math.ceil(len(rows)*.95)-1])
    return {'overall': metrics(scores) if scores else {}, 'by_category': {c: metrics([s for s in scores if s.category == c]) for c in sorted({s.category for s in scores})}}


def evaluate(results, root=DEFAULT_ROOT, *, allow_pending=False):
    from benchmark.validate_dataset import validate_dataset
    errors = validate_dataset(root, allow_pending=allow_pending)
    if errors:
        raise ValueError('\n'.join(errors))
    truths = {t.case_id: t for t in load_ground_truth(root).cases}
    scorer, scores, seen = BenchmarkScorer(root), [], set()
    for result in results:
        cid = result['case_id']
        if cid in seen or cid not in truths:
            raise ValueError(f'Duplicate case or missing ground truth: {cid}')
        seen.add(cid)
        expected_version = hashlib.sha256(load_case(cid, root).model_dump_json().encode()).hexdigest()
        if result.get('dataset_version') != expected_version:
            raise ValueError(f'Fixture version mismatch: {cid}')
        score = scorer.score(result.get('prediction') if result['status'] != 'failed' else None, truths[cid], result.get('source_evidence', {}))
        score.tool_calls = result.get('tool_calls', 0)
        score.latency_ms = result.get('latency_ms', 0)
        score.tool_call_attempts = len(result.get('tool_trajectory', []))
        observed = set()
        for step in result.get('tool_trajectory', []):
            if step.get('error') == 'duplicate_tool_call':
                score.blocked_duplicate_tool_calls += 1
                score.unnecessary_tool_calls += 1
            if step.get('error') or step.get('observation') is None:
                continue
            key = json.dumps([step['tool_name'], step['arguments'], step['observation']], sort_keys=True)
            score.unnecessary_tool_calls += key in observed
            observed.add(key)
        scores.append(score)
    return {'scorer_version': 2, 'provisional': any(truths[s.case_id].status != 'verified' for s in scores),
            'cases': [s.model_dump() for s in scores], 'summary': summarize(scores),
            'error_analysis': [dict(case_id=s.case_id, reasons=[name for name, ok in [('execution', s.execution_success), ('status', s.status_correct), ('category', s.root_cause_correct or s.expected_action == 'abstain'), ('evidence', not s.evidence_applicable or (s.evidence_recall == 1 and s.evidence_precision == 1)), ('unsupported_evidence', not s.unsupported_evidence_ids)] if not ok]) for s in scores if not (s.execution_success and s.status_correct and (not s.evidence_applicable or s.evidence_f1 == 1) and not s.unsupported_evidence_ids)]}


def main():
    from benchmark.benchmark_runner import persist
    parser = argparse.ArgumentParser(description='Offline repeatable scoring of saved benchmark results')
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--allow-pending', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists')
    results = read_json(args.input)
    persist(args.output, evaluate(results if isinstance(results, list) else [results], args.root, allow_pending=args.allow_pending))


if __name__ == '__main__':
    main()
