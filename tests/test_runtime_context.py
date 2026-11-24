from agents.context_builder import ContextBuilder


def test_runtime_context_preserves_evidence_id_with_bounded_content():
    from models.evidence_record import EvidenceRecord

    builder = ContextBuilder(max_observation_chars=300)
    record = EvidenceRecord.create(source_type="job_log", source_ref="job/1", content="x" * 10000)
    observation = builder.truncate_tool_result({"records": [record.model_dump(mode="json")]})
    assert record.evidence_id in observation
    assert len(observation) <= 300
    messages = builder.build(system_prompt="CI", history=[], current_user_message=observation)
    assert messages[0] == {"role": "system", "content": "CI"}
    assert messages[1]["content"] == observation
