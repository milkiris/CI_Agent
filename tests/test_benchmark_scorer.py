"""Offline scorer regressions; no model calls."""
import pytest
from benchmark.dataset import load_ground_truth, load_fixtures
from benchmark.scorer import BenchmarkScorer, summarize, CaseScore


def test_missing_prediction_is_execution_failure():
    truth = load_ground_truth().cases[0]
    score = BenchmarkScorer().score(None, truth, {})
    assert not score.execution_success
    assert not score.status_correct


def test_nonexistent_evidence_cannot_score():
    truth = next(t for t in load_ground_truth().cases if t.expected_action == 'diagnose')
    fixtures = load_fixtures(truth.case_id)
    prediction = dict(run_id=fixtures.workflow.id, status='diagnosed', root_cause_category=truth.category,
                      root_cause='test', evidence_ids=['missing'])
    score = BenchmarkScorer().score(prediction, truth, {})
    assert score.root_cause_correct
    assert score.evidence_precision == score.evidence_recall == 0
    assert score.invalid_evidence_ids == ['missing']
    assert score == BenchmarkScorer().score(prediction, truth, {})


@pytest.mark.parametrize('expected', ['diagnose', 'abstain'])
def test_abstention_status(expected):
    truth = next(t for t in load_ground_truth().cases if t.expected_action == expected)
    prediction = dict(run_id=load_fixtures(truth.case_id).workflow.id, status='abstained', abstain_reason='insufficient evidence')
    score = BenchmarkScorer().score(prediction, truth, {})
    assert score.status_correct == (expected == 'abstain')
    assert not score.root_cause_correct


def test_summary_denominators_include_failures():
    rows = [CaseScore(case_id='code_001', category='code_regression', expected_action='diagnose', predicted_status='diagnosed', root_cause_correct=True),
            CaseScore(case_id='code_002', category='code_regression', expected_action='diagnose')]
    summary = summarize(rows)['overall']
    assert summary['overall_correct_diagnosis_rate'] == .5
    assert summary['selective_accuracy'] == 1


def test_abstain_excluded_from_evidence_average():
    row = CaseScore(case_id='unknown_001', category='unknown', expected_action='abstain', evidence_applicable=False)
    assert summarize([row])['overall']['evidence_f1'] is None


@pytest.mark.parametrize('line,valid', [(21, True), (22, True), (999, False), (17, False)])
def test_diff_claim_new_side_lines(line, valid):
    from investigation.evidence_validator import EvidenceValidator
    from models.diagnosis_report import EvidenceClaim
    content = {'files': [{'filename': 'workflow.yml', 'patch': '@@ -18,7 +18,7 @@ jobs:\n context\n context\n context\n-old\n+new\n tail'}]}
    errors = EvidenceValidator()._validate_claim(EvidenceClaim(evidence_id='e', file_path='workflow.yml', line_number=line), content)
    assert (not errors) == valid
    assert EvidenceValidator()._validate_claim(EvidenceClaim(evidence_id='e', file_path='wrong'), content)


def test_derived_signal_alignment_and_tamper():
    from parsers.pytest_parser import PytestLogParser
    from benchmark.dataset import load_case
    from models.evidence_record import EvidenceRecord
    truth = next(t for t in load_ground_truth().cases if t.case_id == 'code_001')
    fixtures = load_fixtures(truth.case_id)
    span = load_case(truth.case_id).logs[0]
    raw = '\n'.join(fixtures.job_logs.splitlines()[span.start_line-1:span.end_line])
    signal = PytestLogParser().parse(job_id=span.job_id, content=raw, truncated=span.truncated)[0]
    record = EvidenceRecord.create(source_type='failure_signal', source_ref=f'job/{span.job_id}/signal/{signal.signal_id}', content=signal.model_dump_json(), run_id=fixtures.workflow.id, head_sha=fixtures.workflow.head_sha)
    pred = dict(run_id=fixtures.workflow.id, status='diagnosed', root_cause='test', root_cause_category=truth.category, evidence_ids=[record.evidence_id])
    score = BenchmarkScorer().score(pred, truth, {record.evidence_id:record.model_dump()})
    assert score.evidence_precision == 1
    bad = record.model_dump(); bad['content'] = '{}'
    assert BenchmarkScorer().score(pred, truth, {record.evidence_id:bad}).invalid_evidence_ids


def test_duplicate_attempts_and_replay():
    import hashlib
    from benchmark.dataset import load_case
    from benchmark.scorer import evaluate
    case = load_case('unknown_001')
    prediction = dict(run_id=load_fixtures(case.case_id).workflow.id, status='abstained', abstain_reason='missing logs')
    rows = [dict(case_id=case.case_id, dataset_version=hashlib.sha256(case.model_dump_json().encode()).hexdigest(), status='abstained', prediction=prediction, tool_calls=1, tool_trajectory=[dict(tool_name='logs', arguments={}, observation='x'), dict(tool_name='logs', arguments={}, error='duplicate_tool_call')])]
    result = evaluate(rows, allow_pending=True)
    assert result == evaluate(rows, allow_pending=True)
    assert result['cases'][0]['unnecessary_tool_calls'] == 1
    assert result['cases'][0]['tool_call_attempts'] == 2
    assert result['cases'][0]['blocked_duplicate_tool_calls'] == 1
    assert result['error_analysis'] == []
