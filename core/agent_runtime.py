# 驱动模型与工具循环，控制调用额度、重复请求和整体超时。
import asyncio
import json
import time
import math
from pydantic import ValidationError

from collections.abc import Awaitable, Callable
from typing import Any, Literal

from agents.state import AgentState, AgentStep, AgentResult
from agents.context_builder import ContextBuilder
from errors.llm import (
    LLMAuthenticationError,
    LLMTimeoutError,
    LLMUnavailableError,
)

from tools.registry import ToolRegistry
from tools.base import ToolError

from generation.llm import LLMService
from memory.conversation_store import ConversationStore

from core.config import (
    MAX_AGENT_STEPS,
    MAX_TOOL_CALLS,
    TOOL_TIMEOUT_SECONDS,
)

from observability.tracing import get_tracer
from opentelemetry.trace import Status, StatusCode


tracer = get_tracer(__name__)


# ============================================================
# Default System Prompt
# ============================================================

ENTERPRISE_SYSTEM_PROMPT = (
    "You are an enterprise knowledge assistant. "
    "Use the available tools when needed to answer the user's question. "

    # Tool stopping rule
    "When a tool result provides direct and sufficient evidence to answer "
    "the user's question, stop calling tools and answer immediately using "
    "that evidence. "

    "Do not perform another search merely to confirm, verify, or rephrase "
    "information that is already directly supported by retrieved evidence. "

    "For example, if the user asks for an amount, entitlement, person, rule, "
    "condition, or policy and the retrieved text explicitly states that fact, "
    "the evidence is sufficient and you should stop using tools. "

    # When another search is justified
    "Search again only when the previous search does not contain enough "
    "information to answer the user's question. "

    "A follow-up search should attempt to retrieve genuinely missing "
    "information, not merely confirm information already retrieved. "

    # Unanswerable questions
    "If the first search does not provide sufficient evidence, you may make "
    "one reasonable follow-up search using a better or more specific query. "

    "If the requested fact is still unsupported after that follow-up search, "
    "stop searching and explain that the available knowledge base does not "
    "provide enough information to answer the question. "

    "Do not repeatedly reformulate searches solely to prove that information "
    "is absent. "

    # Explicit missing-source evidence
    "If retrieved content explicitly states that the requested information "
    "is covered by another policy or document that is not available in the "
    "knowledge base, treat that as sufficient evidence to stop searching and "
    "explain the limitation. "

    # Answer behavior
    "Base the final answer only on information supported by tool results. "
    "Do not invent missing facts. "

    "Answer the user's specific question directly and avoid adding unrelated "
    "details unless they are necessary to understand the answer."
)


# ============================================================
# Runtime Extension Contracts
# ============================================================

ToolResultCallback = Callable[
    [str, dict[str, Any], Any],
    Awaitable[None],
]

DuplicatePolicy = Literal["stop", "feedback"]


# ============================================================
# Agent Runtime
# ============================================================

class AgentRuntime:

    def __init__(
        self,
        llm_service: LLMService,
        tool_registry: ToolRegistry,
        conversation_store: ConversationStore,
        context_builder: ContextBuilder,
        max_iteration: int = MAX_AGENT_STEPS,
        max_tool_calls: int = MAX_TOOL_CALLS,
        system_prompt: str | None = None,
        on_tool_result: ToolResultCallback | None = None,
        duplicate_policy: DuplicatePolicy = "stop",
        max_run_seconds: float = 60.0,
    ):
        if max_iteration <= 0:
            raise ValueError("max_iteration must be greater than zero")

        if max_tool_calls < 0:
            raise ValueError("max_tool_calls cannot be negative")

        if duplicate_policy not in ("stop", "feedback"):
            raise ValueError(
                f"Unsupported duplicate policy: {duplicate_policy}"
            )

        if not math.isfinite(max_run_seconds) or max_run_seconds <= 0:
            raise ValueError("max_run_seconds must be finite and greater than zero")
        self.max_run_seconds = max_run_seconds
        self.terminal_action_names: frozenset[str] = frozenset()

        self.llm_service = llm_service
        self.tool_registry = tool_registry
        self.conversation_store = conversation_store
        self.context_builder = context_builder

        self.max_iteration = max_iteration
        self.max_tool_calls = max_tool_calls

        # Configurable business-specific system prompt.
        self.system_prompt = (
            system_prompt
            if system_prompt is not None
            else ENTERPRISE_SYSTEM_PROMPT
        )

        # Optional business-specific callback.
        # Runtime itself does not depend on DiagnosisState
        # or EvidenceStore.
        self.on_tool_result = on_tool_result

        # Enterprise: stop immediately.
        # CI Investigation: return feedback to the LLM.
        self.duplicate_policy = duplicate_policy

    # ========================================================
    # Utility Methods
    # ========================================================

    def _tool_call_signature(
        self,
        tool_name: str,
        arguments: dict,
    ) -> str:
        """
        Generate a deterministic signature for duplicate detection.
        """

        normalized_args = json.dumps(
            arguments,
            sort_keys=True,
            ensure_ascii=False,
        )

        return f"{tool_name}:{normalized_args}"

    def _record_agent_result(
        self,
        span,
        result: AgentResult,
    ) -> AgentResult:
        """
        Record execution metrics and errors.
        """

        span.set_attribute(
            "agent.steps",
            len(result.steps),
        )

        span.set_attribute(
            "agent.tool_calls",
            result.total_tool_calls,
        )

        span.set_attribute("agent.llm_iterations", result.total_llm_iterations)

        if result.error:
            span.set_attribute(
                "agent.error",
                result.error,
            )

            span.set_status(
                Status(
                    StatusCode.ERROR,
                    result.error,
                )
            )

        return result

    async def _save_turn(
        self,
        conversation_id: str,
        user_message: str,
        assistant_message: str,
    ) -> None:

        await self.conversation_store.append_message(
            conversation_id,
            {
                "role": "user",
                "content": user_message,
            },
        )

        await self.conversation_store.append_message(
            conversation_id,
            {
                "role": "assistant",
                "content": assistant_message,
            },
        )

    # ========================================================
    # Agent Execution
    # ========================================================

    async def run(
        self,
        conversation_id: str,
        user_message: str,
        *,
        on_tool_result: ToolResultCallback | None = None,
    ) -> AgentResult:
        """Bound the entire run, including history, LLM, tools and callbacks."""
        state = AgentState()
        deadline = asyncio.timeout(self.max_run_seconds)
        try:
            async with deadline:
                return await self._run(
                    conversation_id, user_message, state=state,
                    on_tool_result=on_tool_result,
                )
        except TimeoutError:
            if not deadline.expired():
                raise
            return AgentResult(
                answer="The investigation time budget was exhausted.",
                steps=state.steps,
                total_tool_calls=state.tool_calls,
                total_llm_iterations=state.llm_iterations,
                error="run_timeout",
            )

    async def _run(
        self,
        conversation_id: str,
        user_message: str,
        *,
        state: AgentState,
        on_tool_result: ToolResultCallback | None = None,
    ) -> AgentResult:

        with tracer.start_as_current_span("agent.run") as span:

            span.set_attribute(
                "conversation.id",
                conversation_id,
            )

            span.set_attribute(
                "agent.max_iterations",
                self.max_iteration,
            )

            span.set_attribute(
                "agent.max_tool_calls",
                self.max_tool_calls,
            )

            span.set_attribute(
                "agent.duplicate_policy",
                self.duplicate_policy,
            )

            try:

                # Each execution maintains independent runtime state.
                seen_tool_calls: set[str] = set()

                # A per-run callback can override the default callback.
                # This allows each CI investigation to use its own
                # DiagnosisState and EvidenceStore.
                tool_result_callback = (
                    on_tool_result
                    if on_tool_result is not None
                    else self.on_tool_result
                )

                # --------------------------------------------
                # 1. Build initial context
                # --------------------------------------------

                history = await self.conversation_store.get_messages(
                    conversation_id
                )

                messages = self.context_builder.build(
                    system_prompt=self.system_prompt,
                    history=history,
                    current_user_message=user_message,
                )

                state.messages = messages

                tools = [
                    tool.schema()
                    for tool in self.tool_registry.list_tools()
                ]

                # ============================================
                # 2. Agent Loop
                # ============================================

                for iteration in range(self.max_iteration):
                    state.llm_iterations += 1

                    span.set_attribute(
                        "agent.current_iteration",
                        iteration + 1,
                    )

                    # ----------------------------------------
                    # 2.1 LLM decision
                    # ----------------------------------------

                    try:

                        response_message = (
                            await self.llm_service.chat_with_tools(
                                messages=state.messages,
                                tools=tools,
                            )
                        )

                    except LLMAuthenticationError:
                        return self._record_agent_result(span, AgentResult(
                            answer="LLM authentication failed; check DEEPSEEK_API_KEY",
                            steps=state.steps,
                            total_tool_calls=state.tool_calls,
                            total_llm_iterations=state.llm_iterations,
                            error="llm_authentication_error",
                        ))

                    except LLMTimeoutError:

                        result = AgentResult(
                            answer=(
                                "LLM timed out. "
                                "Please try again later."
                            ),
                            steps=state.steps,
                            total_tool_calls=state.tool_calls,
                            total_llm_iterations=state.llm_iterations,
                            error="llm_timeout",
                        )

                        return self._record_agent_result(
                            span,
                            result,
                        )

                    except LLMUnavailableError:

                        result = AgentResult(
                            answer=(
                                "The language model service is "
                                "temporarily unavailable. "
                                "Please try again later."
                            ),
                            steps=state.steps,
                            total_tool_calls=state.tool_calls,
                            total_llm_iterations=state.llm_iterations,
                            error="llm_unavailable",
                        )

                        return self._record_agent_result(
                            span,
                            result,
                        )

                    # ----------------------------------------
                    # 2.2 Extract tool calls
                    # ----------------------------------------

                    tool_calls = getattr(
                        response_message,
                        "tool_calls",
                        None,
                    )

                    # A business adapter may recognize terminal decisions sent in
                    # the function-call envelope. They still pass through the
                    # normal final-output parser and evidence validation.
                    terminal_answer = None
                    if tool_calls and len(tool_calls) == 1:
                        call = tool_calls[0]
                        if call.function.name in self.terminal_action_names:
                            try:
                                payload = json.loads(call.function.arguments)
                                if not isinstance(payload, dict):
                                    raise ValueError("Terminal arguments must be an object")
                                if payload.get("action", call.function.name) != call.function.name:
                                    raise ValueError("Conflicting terminal action")
                                payload["action"] = call.function.name
                                terminal_answer = json.dumps(payload, ensure_ascii=False)
                            except (ValueError, TypeError):
                                # Fail through the existing final-output parser,
                                # never execute a malformed terminal as a tool.
                                terminal_answer = "Invalid terminal decision arguments"
                            tool_calls = None

                    # No tool calls -> final response.
                    #
                    # Runtime returns raw model output.
                    # DiagnosisAgent is responsible for parsing
                    # DiagnosisDraft and validating evidence IDs.

                    if not tool_calls:

                        answer = terminal_answer if terminal_answer is not None else (response_message.content or "")

                        await self._save_turn(
                            conversation_id,
                            user_message,
                            answer,
                        )

                        result = AgentResult(
                            answer=answer,
                            steps=state.steps,
                            total_tool_calls=state.tool_calls,
                            total_llm_iterations=state.llm_iterations,
                        )

                        return self._record_agent_result(
                            span,
                            result,
                        )

                    # ----------------------------------------
                    # 2.3 Record assistant tool-call message
                    # ----------------------------------------

                    state.messages.append(
                        response_message.model_dump(
                            exclude_none=True
                        )
                    )

                    # ========================================
                    # 3. Execute requested tool calls
                    # ========================================

                    for tool_call in tool_calls:

                        tool_name = tool_call.function.name

                        # ------------------------------------
                        # 3.1 Parse tool arguments
                        # ------------------------------------

                        try:

                            arguments = json.loads(
                                tool_call.function.arguments
                            )

                            if not isinstance(arguments, dict):
                                raise ValueError(
                                    "Tool arguments must be a JSON object"
                                )

                        except (ValueError, TypeError):

                            error_observation = {
                                "error_type": "invalid_tool_arguments",
                                "message": (
                                    "Tool arguments must be "
                                    "a valid JSON object."
                                ),
                            }

                            step = AgentStep(
                                step_id=len(state.steps) + 1,
                                tool_name=tool_name,
                                arguments={},
                                observation=error_observation,
                                latency_ms=0.0,
                                error="invalid_tool_arguments",
                            )

                            state.steps.append(step)

                            state.messages.append({
                                "role": "tool",
                                "tool_call_id": tool_call.id,
                                "content": json.dumps(
                                    error_observation
                                ),
                            })

                            continue

                        # ------------------------------------
                        # 3.2 Resolve tool from registry
                        # ------------------------------------

                        tool = self.tool_registry.get(tool_name)

                        if tool is None:

                            error_observation = {
                                "error_type": "tool_not_found",
                                "message": (
                                    f"Unknown tool: {tool_name}"
                                ),
                            }

                            step = AgentStep(
                                step_id=len(state.steps) + 1,
                                tool_name=tool_name,
                                arguments=arguments,
                                observation=error_observation,
                                latency_ms=0.0,
                                error="tool_not_found",
                            )

                            state.steps.append(step)

                            state.messages.append({
                                "role": "tool",
                                "tool_call_id": tool_call.id,
                                "content": json.dumps(
                                    error_observation
                                ),
                            })

                            continue

                        # ------------------------------------
                        # 3.3 Duplicate detection
                        # ------------------------------------

                        try:
                            arguments = tool.args_schema.model_validate(arguments).model_dump(mode="json")
                        except ValidationError:
                            observation = {"error_type": "validation_error", "message": "Invalid tool arguments"}
                            state.steps.append(AgentStep(
                                step_id=len(state.steps) + 1, tool_name=tool_name,
                                arguments=arguments, observation=observation,
                                error="validation_error", latency_ms=0.0,
                            ))
                            state.messages.append({"role": "tool", "tool_call_id": tool_call.id,
                                                   "content": json.dumps(observation)})
                            continue

                        signature = self._tool_call_signature(
                            tool_name,
                            arguments,
                        )

                        if signature in seen_tool_calls:

                            error_observation = {
                                "error_type": "duplicate_tool_call",
                                "message": (
                                    "This action has already been attempted. "
                                    "Use existing evidence, choose another "
                                    "tool, or abstain."
                                ),
                            }

                            step = AgentStep(
                                step_id=len(state.steps) + 1,
                                tool_name=tool_name,
                                arguments=arguments,
                                observation=error_observation,
                                latency_ms=0.0,
                                error="duplicate_tool_call",
                            )

                            state.steps.append(step)

                            span.add_event(
                                "agent.duplicate_tool_call",
                                {
                                    "tool.name": tool_name,
                                    "agent.duplicate_policy": (
                                        self.duplicate_policy
                                    ),
                                },
                            )

                            # Enterprise behavior:
                            # Stop immediately.

                            if self.duplicate_policy == "stop":

                                fallback_answer = (
                                    "The agent stopped because it "
                                    "attempted the same tool call "
                                    "repeatedly."
                                )

                                await self._save_turn(
                                    conversation_id,
                                    user_message,
                                    fallback_answer,
                                )

                                result = AgentResult(
                                    answer=fallback_answer,
                                    steps=state.steps,
                                    total_tool_calls=state.tool_calls,
                                    total_llm_iterations=state.llm_iterations,
                                    error="duplicate_tool_call",
                                )

                                return self._record_agent_result(
                                    span,
                                    result,
                                )

                            # CI behavior:
                            # Reject duplicate execution and return
                            # feedback to the model.

                            state.messages.append({
                                "role": "tool",
                                "tool_call_id": tool_call.id,
                                "content": json.dumps(
                                    error_observation
                                ),
                            })

                            # Duplicate requests do not consume
                            # the actual tool execution budget.
                            continue

                        # ------------------------------------
                        # 3.4 Check tool execution budget
                        # ------------------------------------

                        if state.tool_calls >= self.max_tool_calls:

                            fallback_answer = (
                                "I could not complete the request "
                                "because the maximum number of "
                                "tool calls was reached."
                            )

                            await self._save_turn(
                                conversation_id,
                                user_message,
                                fallback_answer,
                            )

                            result = AgentResult(
                                answer=fallback_answer,
                                steps=state.steps,
                                total_tool_calls=state.tool_calls,
                                total_llm_iterations=state.llm_iterations,
                                error="max_tool_calls_exceeded",
                            )

                            return self._record_agent_result(
                                span,
                                result,
                            )

                        seen_tool_calls.add(signature)

                        # ------------------------------------
                        # 3.5 Execute through BaseTool boundary
                        # ------------------------------------

                        start = time.perf_counter()

                        # Runtime is the single source of truth
                        # for actual tool invocation counts.
                        #
                        # Count attempted invocations, including
                        # timeouts and execution failures.

                        state.tool_calls += 1

                        try:

                            # BaseTool owns the individual tool timeout.
                            # run() separately enforces the overall deadline.
                            tool_result = await tool.invoke(arguments)

                        except Exception as exc:

                            latency_ms = (
                                time.perf_counter() - start
                            ) * 1000

                            span.record_exception(exc)

                            error_observation = {
                                "error_type": "runtime_error",
                                "message": str(exc),
                            }

                            step = AgentStep(
                                step_id=len(state.steps) + 1,
                                tool_name=tool_name,
                                arguments=arguments,
                                observation=error_observation,
                                latency_ms=latency_ms,
                                error="runtime_error",
                            )

                            state.steps.append(step)

                            state.messages.append({
                                "role": "tool",
                                "tool_call_id": tool_call.id,
                                "content": (
                                    self.context_builder
                                    .truncate_tool_result(
                                        error_observation
                                    )
                                ),
                            })

                            continue

                        # ------------------------------------
                        # 3.8 Handle structured ToolError
                        # ------------------------------------

                        if isinstance(tool_result, ToolError):

                            latency_ms = (
                                time.perf_counter() - start
                            ) * 1000

                            observation = tool_result.model_dump(
                                mode="json"
                            )

                            step = AgentStep(
                                step_id=len(state.steps) + 1,
                                tool_name=tool_name,
                                arguments=arguments,
                                observation=observation,
                                latency_ms=latency_ms,
                                error=tool_result.error_type,
                            )

                            state.steps.append(step)

                            state.messages.append({
                                "role": "tool",
                                "tool_call_id": tool_call.id,
                                "content": (
                                    self.context_builder
                                    .truncate_tool_result(
                                        observation
                                    )
                                ),
                            })

                            # Do not execute business callbacks
                            # for unsuccessful tool results.
                            continue

                        # ------------------------------------
                        # 3.9 Successful tool result callback
                        # ------------------------------------

                        # CI-specific synchronization can happen
                        # through this callback:
                        #
                        # Tool Result
                        #     -> Evidence IDs
                        #     -> EvidenceStore validation
                        #     -> DiagnosisState update
                        #
                        # Runtime does not import or modify
                        # CI-specific business models.

                        if tool_result_callback is not None:

                            try:

                                with tracer.start_as_current_span(
                                    "agent.on_tool_result"
                                ) as callback_span:

                                    callback_span.set_attribute(
                                        "tool.name",
                                        tool_name,
                                    )

                                    await asyncio.wait_for(
                                        tool_result_callback(
                                            tool_name,
                                            arguments,
                                            tool_result,
                                        ),
                                        timeout=TOOL_TIMEOUT_SECONDS,
                                    )

                            except Exception as exc:

                                latency_ms = (
                                    time.perf_counter() - start
                                ) * 1000

                                span.record_exception(exc)

                                error_observation = {
                                    "error_type": (
                                        "tool_result_sync_error"
                                    ),
                                    "message": (
                                        "Tool execution succeeded, "
                                        "but business-state "
                                        "synchronization failed."
                                    ),
                                    "cause": str(exc),
                                }

                                step = AgentStep(
                                    step_id=len(state.steps) + 1,
                                    tool_name=tool_name,
                                    arguments=arguments,
                                    observation=error_observation,
                                    latency_ms=latency_ms,
                                    error="tool_result_sync_error",
                                )

                                state.steps.append(step)

                                span.add_event(
                                    "agent.tool_result_sync_error",
                                    {
                                        "tool.name": tool_name,
                                        "error.type": (
                                            type(exc).__name__
                                        ),
                                    },
                                )

                                # Fail closed:
                                # The tool may have succeeded, but
                                # its evidence cannot be trusted
                                # until synchronization succeeds.

                                fallback_answer = (
                                    "The agent stopped because "
                                    "tool-result synchronization "
                                    "failed."
                                )

                                result = AgentResult(
                                    answer=fallback_answer,
                                    steps=state.steps,
                                    total_tool_calls=state.tool_calls,
                                    total_llm_iterations=state.llm_iterations,
                                    error="tool_result_sync_error",
                                )

                                return self._record_agent_result(
                                    span,
                                    result,
                                )

                        # ------------------------------------
                        # 3.10 Build successful observation
                        # ------------------------------------

                        latency_ms = (
                            time.perf_counter() - start
                        ) * 1000

                        observation = tool_result.model_dump(
                            mode="json"
                        )

                        step = AgentStep(
                            step_id=len(state.steps) + 1,
                            tool_name=tool_name,
                            arguments=arguments,
                            observation=observation,
                            latency_ms=latency_ms,
                        )

                        state.steps.append(step)

                        # ------------------------------------
                        # 3.11 Return observation to LLM
                        # ------------------------------------

                        truncated_observation = (
                            self.context_builder
                            .truncate_tool_result(observation)
                        )

                        state.messages.append({
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": truncated_observation,
                        })

                    # All requested tools have been processed.
                    #
                    # Return to the existing outer Agent Loop.
                    # The LLM can choose another tool or produce
                    # its final response based on observations.

                # ============================================
                # 4. Maximum iteration safety stop
                # ============================================

                fallback_answer = (
                    "I could not complete the request "
                    "within the maximum number of agent steps."
                )

                await self._save_turn(
                    conversation_id,
                    user_message,
                    fallback_answer,
                )

                result = AgentResult(
                    answer=fallback_answer,
                    steps=state.steps,
                    total_tool_calls=state.tool_calls,
                    total_llm_iterations=state.llm_iterations,
                    error="max_agent_steps_exceeded",
                )

                return self._record_agent_result(
                    span,
                    result,
                )

            # ================================================
            # 5. Unexpected Runtime failure
            # ================================================

            except Exception as exc:

                span.record_exception(exc)

                span.set_status(
                    Status(
                        StatusCode.ERROR,
                        str(exc),
                    )
                )

                return AgentResult(
                    answer=f"Runtime failed ({type(exc).__name__})",
                    steps=state.steps,
                    total_tool_calls=state.tool_calls,
                    total_llm_iterations=state.llm_iterations,
                    error="runtime_exception",
                )
