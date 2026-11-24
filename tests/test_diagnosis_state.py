from errors.agent import ToolCallBlockedError

import pytest

from agents.diagnosis_state import DiagnosisState


def test_initial_state():
    state = DiagnosisState(run_id=123)

    assert state.status == "investigating"
    assert state.tool_calls == 0
    assert state.max_tool_calls == 5
    assert state.evidence_ids == []


def test_tool_budget():
    state = DiagnosisState(
        run_id=123,
        max_tool_calls=2,
    )

    state.record_tool_call(
        "get_job_logs", {"job_id": 1}
    )
    state.record_tool_call(
        "get_job_logs", {"job_id": 2}
    )

    assert state.tool_calls == 2

    assert not state.can_call_tool(
        "get_job_logs", {"job_id": 3}
    )

    with pytest.raises(ToolCallBlockedError):
        state.record_tool_call(
            "get_job_logs", {"job_id": 3}
        )


def test_duplicate_action():
    state = DiagnosisState(run_id=123)

    args = {"job_id": 456}

    state.record_tool_call(
        "get_job_logs", args
    )

    assert not state.can_call_tool(
        "get_job_logs", args
    )


def test_canonical_arguments():
    state = DiagnosisState(run_id=123)

    key1 = state.make_action_key(
        "get_commit_diff",
        {"base_sha": "aaa", "head_sha": "bbb"},
    )

    key2 = state.make_action_key(
        "get_commit_diff",
        {"head_sha": "bbb", "base_sha": "aaa"},
    )

    assert key1 == key2


def test_evidence_deduplication():
    state = DiagnosisState(run_id=123)

    state.add_evidence("E001")
    state.add_evidence("E001")

    assert state.evidence_ids == ["E001"]


def test_completed_state_blocks_tools():
    state = DiagnosisState(
        run_id=123,
        status="completed",
    )

    assert not state.can_call_tool(
        "get_job_logs", {"job_id": 456}
    )
