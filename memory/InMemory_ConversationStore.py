# memory/InMemory_ConversationStore.py
# suitable for failure tests
from memory.conversation_store import ConversationStore

class InMemoryConversationStore(ConversationStore):

    def __init__(self):
        self.data = {}

    async def get_messages(self, conversation_id: str) -> list[dict]:

        return self.data.get(conversation_id, []).copy()

    async def append_message(self, conversation_id: str, message: dict) -> None:

        self.data.setdefault(conversation_id, []).append(message)

    async def clear(self, conversation_id: str) -> None:

        self.data.pop(
            conversation_id,
            None
        )