import pytest

from memory.InMemory_ConversationStore import (
    InMemoryConversationStore,
)

from agent.context_builder import ContextBuilder

@pytest.mark.asyncio
async def test_conversation_isolation():

    store = InMemoryConversationStore()

    await store.append_message(
        "conversation-a",
        {
            "role": "user",
            "content": "My policy is annual leave.",
        },
    )

    await store.append_message(
        "conversation-b",
        {
            "role": "user",
            "content": "Tell me about MFA.",
        },
    )

    history_a = await store.get_messages(
        "conversation-a"
    )

    history_b = await store.get_messages(
        "conversation-b"
    )

    assert len(history_a) == 1
    assert len(history_b) == 1

    assert (
        history_a[0]["content"]
        == "My policy is annual leave."
    )

    assert (
        history_b[0]["content"]
        == "Tell me about MFA."
    )
    

@pytest.mark.asyncio
async def test_history_truncation():

    builder = ContextBuilder(
        max_history_messages=4,
        max_tool_result_length=1000,
        max_context_tokens=10000,
    )

    history = [
        {
            "role": "user",
            "content": f"message-{i}",
        }
        for i in range(10)
    ]

    truncated = builder.truncate_history(
        history
    )

    assert len(truncated) == 4

    assert truncated[0]["content"] == "message-6"
    assert truncated[-1]["content"] == "message-9"


@pytest.mark.asyncio
async def test_tool_result_truncation():

    builder = ContextBuilder(
        max_history_messages=10,
        max_tool_result_length=100,
        max_context_tokens=10000,
    )

    result = "x" * 1000

    truncated = builder.truncate_tool_result(
        result
    )

    assert len(truncated) < len(result)

    assert "tool result truncated" in truncated
    

@pytest.mark.asyncio
async def test_context_budget():

    builder = ContextBuilder(
        max_history_messages=100,
        max_tool_result_length=1000,
        max_context_tokens=100,
    )

    history = [
        {
            "role": "user",
            "content": "x" * 200,
        }
        for _ in range(20)
    ]

    messages = builder.build(
        system_prompt="You are an assistant.",
        history=history,
        current_user_message="Current question",
    )

    assert (
        builder.estimate_tokens(messages)
        <= 100
    )

    assert messages[-1]["content"] == "Current question"