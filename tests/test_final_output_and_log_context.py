import pytest
from models.diagnosis import parse_final_decision
from models.evidence_record import EvidenceRecord
from agents.context_builder import ContextBuilder


@pytest.mark.parametrize('text', [
    '{"action":"abstain","reason":"Need diff"}',
    'Explanation\n{"action":"abstain","reason":"Need diff"}',
    '```json\n{"action":"abstain","reason":"Need diff"}\n```',
])
def test_extract_single_decision(text):
    assert parse_final_decision(text).reason == 'Need diff'


@pytest.mark.parametrize('text', [
    'No JSON', '{bad json}',
    '{"action":"abstain"} {"action":"final"}',
    '{"nested":{"action":"abstain"}}',
    '{"action":"abstain","status":"diagnosed"}',
])
def test_reject_invalid_or_ambiguous_decision(text):
    with pytest.raises(ValueError):
        parse_final_decision(text)


def test_failure_excerpt_and_truthful_truncation():
    content = 'checkout noise\n' * 1000 + '=== FAILURES ===\nassert 500 == 401\n' + 'cleanup\n' * 1000
    record = EvidenceRecord.create(source_type='job_log', source_ref='job/1', content=content)
    observation = ContextBuilder(max_observation_chars=600).build_tool_observation([record])
    assert 'assert 500 == 401' in observation
    assert 'Source truncated: False' in observation
    assert 'Context truncated: True' in observation
    assert record.evidence_id in observation
    assert len(observation) <= 600
    assert record.content == content


def test_multiple_records_obey_total_budget():
    records = [EvidenceRecord.create(source_type='job_log', source_ref=f'job/{i}', content='short') for i in range(10)]
    observation = ContextBuilder(max_observation_chars=600).build_tool_observation(records)
    assert len(observation) <= 600
    assert 'Context truncated: False' in observation
