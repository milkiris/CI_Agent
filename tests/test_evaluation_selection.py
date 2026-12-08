"""Selection checks run without model calls."""
import pytest
from benchmark.dataset import DEFAULT_ROOT
from benchmark.validate_dataset import validate_dataset
from evaluation.agent_evaluator import AgentEvaluator
from evaluation.schemas import EvaluationConfig


def test_pending_errors_only_include_selected_cases():
    errors = validate_dataset(DEFAULT_ROOT, case_ids=['code_001', 'code_002'])
    pending = [e for e in errors if 'verification is pending' in e]
    assert pending
    assert all(e.startswith(('code_001:', 'code_002:')) for e in pending)


def test_default_still_validates_full_dataset():
    errors = validate_dataset(DEFAULT_ROOT)
    assert any(e.startswith('dep_001:') and 'pending' in e for e in errors)


def test_selected_pending_can_be_explicitly_allowed():
    assert validate_dataset(DEFAULT_ROOT, case_ids=['code_001'], allow_pending=True) == []


def test_unknown_and_empty_selection_rejected():
    assert any('Unknown case IDs' in e for e in validate_dataset(DEFAULT_ROOT, case_ids=['code_999']))
    assert any('Select at least one case' in e for e in validate_dataset(DEFAULT_ROOT, case_ids=[]))


async def test_evaluator_passes_selection_before_inference(monkeypatch):
    observed = {}

    def validate(root, *, allow_pending, case_ids):
        observed.update(case_ids=case_ids, allow_pending=allow_pending)
        return ['selected validation failure']

    monkeypatch.setattr('benchmark.validate_dataset.validate_dataset', validate)
    with pytest.raises(ValueError, match='selected validation failure'):
        await AgentEvaluator().evaluate({'rule': object()}, iter(['code_001', 'code_002']),
            EvaluationConfig(systems=['rule']))
    assert observed == {'case_ids': ['code_001', 'code_002'], 'allow_pending': False}
