# memory/redis_conversation_store.py
# 实际生产用
import json
from redis.asyncio import Redis
from memory.conversation_store import ConversationStore


class RedisConversationStore(ConversationStore):

    def __init__(self, redis_client: Redis, ttl_seconds: int = 3600, max_stored_messages: int = 100):
        self.redis = redis_client
        self.ttl_seconds = ttl_seconds
        self.max_stored_messages = max_stored_messages

    def _key(self, conversation_id: str) -> str:
        return f"conversation:{conversation_id}"

    async def get_messages(self, conversation_id: str) -> list[dict]:
        key = self._key(conversation_id)
        values = await self.redis.lrange(key, 0, -1)

        return [json.loads(value) for value in values]

    async def append_message(self, conversation_id: str, message: dict) -> None:
        key = self._key(conversation_id)
        # rpush = right push
        await self.redis.rpush(key, json.dumps(message))

        # Redis 内也不要无限增长, ltrim修剪列表
        await self.redis.ltrim(key, -self.max_stored_messages, -1)

        # 每次 conversation 活跃就刷新 TTL, 刷新过期时间 (TTL = Time To Live)
        await self.redis.expire(key, self.ttl_seconds)

    async def clear(self, conversation_id: str) -> None:

        await self.redis.delete(
            self._key(conversation_id)
        )