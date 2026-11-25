from agents.diagnosis_state import DiagnosisState


def test_initial_state():
    state = DiagnosisState(run_id=123)
    assert state.status == "investigating"
    assert state.tool_calls == state.steps == state.llm_iterations == 0
    assert state.evidence_ids == []


def test_evidence_and_missing_reasons_are_unique():
    state = DiagnosisState(run_id=123)
    for _ in range(2):
        state.add_evidence("E001")
        state.mark_missing("logs unavailable")
    assert state.evidence_ids == ["E001"]
    assert state.missing_evidence == ["logs unavailable"]
