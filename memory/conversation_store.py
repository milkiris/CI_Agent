from copy import deepcopy


class ConversationStore:
    """Process-local conversation history. Not a durable store."""

    def __init__(self):
        self._messages = {}

    async def get_messages(self, conversation_id: str) -> list[dict]:
        return deepcopy(self._messages.get(conversation_id, []))

    async def append_message(self, conversation_id: str, message: dict) -> None:
        self._messages.setdefault(conversation_id, []).append(deepcopy(message))
