
from agents.stop_policy import StopPolicy
from agents.diagnosis_state import DiagnosisState


def test_can_continue():
    state = DiagnosisState(run_id=123)

    result = StopPolicy().check(state)

    assert not result.should_stop
    assert result.reason == "continue"


def test_max_steps():
    state = DiagnosisState(
        run_id=123,
        steps=5,
        max_steps=5,
    )

    result = StopPolicy().check(state)

    assert result.should_stop
    assert result.reason == "max_steps"


def test_tool_budget_exhausted():
    state = DiagnosisState(
        run_id=123,
        tool_calls=5,
        max_tool_calls=5,
    )

    result = StopPolicy().check_tool(
        state,
        "get_job_logs",
        {"job_id": 456},
    )

    assert result.should_stop
    assert result.reason == "max_tool_calls"


def test_duplicate_tool():
    state = DiagnosisState(run_id=123)

    state.record_tool_call(
        "get_job_logs",
        {"job_id": 456},
    )

    result = StopPolicy().check_tool(
        state,
        "get_job_logs",
        {"job_id": 456},
    )

    assert result.should_stop
    assert result.reason == "duplicate_action"


def test_total_timeout():
    state = DiagnosisState(run_id=123)

    result = StopPolicy().check(
        state,
        elapsed_seconds=61,
        max_seconds=60,
    )

    assert result.should_stop
    assert result.reason == "timeout"
