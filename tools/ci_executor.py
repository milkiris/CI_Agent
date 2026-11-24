# tools/ci_executor.py

from typing import Any

from pydantic import ValidationError

from agents.diagnosis_state import DiagnosisState

from tools.base import ToolError
# base里的error 和errors/ 里的各种error也有重合
from errors.agent import ToolCallBlockedError
from tools.registry import ToolRegistry
from tools.ci_tools import CIEvidenceOutput
from investigation.evidence_reconciler import reconcile_evidence
# from investigation.evidence_store import EvidenceStore


async def invoke_ci_tool(
    state: DiagnosisState,
    registry: ToolRegistry,
    tool_name: str,
    # store: EvidenceStore,
    arguments: dict[str, Any],
) -> CIEvidenceOutput | ToolError:

    # 1. Find tool in registry
    tool = registry.get(tool_name)

    if tool is None:
        return ToolError(
            error_type="tool_not_found",
            message=f"Unknown tool: {tool_name}",
        )

    # 2. Validate arguments before consuming budget
    try:
        validated = tool.args_schema.model_validate(
            arguments
        )

    except ValidationError:
        return ToolError(
            error_type="validation_error",
            message="Invalid tool arguments",
        )

    canonical_args = validated.model_dump(
        mode="json"
    )

    # 3. Check budget and duplicate calls
    # try:
    state.record_tool_call(
        tool_name,
        canonical_args,
    )
    # except ToolCallBlockedError:
    #     raise ToolCallBlockedError(
    #                 "Tool Call is Blocked"
    #             )

    # 4. invoke through BaseTool.invoke()
    try:
        result = await registry.invoke(
            tool_name,
            canonical_args,
        )

    except Exception as exc:
        state.mark_missing(
            f"{tool_name}: {type(exc).__name__}"
        )
        raise
    # finally:
    #     reconcile_evidence(state, store)
    

    # 5. Handle structured tool errors
    if isinstance(result, ToolError):
        state.mark_missing(
            f"{tool_name}: {result.error_type}"
        )
        return result

    # 6. Check expected CI result
    if not isinstance(result, CIEvidenceOutput):
        return ToolError(
            error_type="result_validation_error",
            message="Unexpected CI tool result",
        )

    # 7. Update DiagnosisState evidence references
    for evidence_id in result.evidence_ids:
        state.add_evidence(evidence_id)

    return result