# memory/conversation_store.py
from abc import ABC, abstractmethod

# abstractmethod抽象方法，不需要写具体实现

class ConversationStore(ABC):

    @abstractmethod
    async def get_messages(self, conversation_id: str) -> list[dict]:
        pass

    @abstractmethod
    async def append_message(self, conversation_id: str, message: dict) -> None:
        pass

    @abstractmethod
    async def clear(self, conversation_id: str) -> None:
        pass