class ChatService:
    def __init__(self, rag_chain):
        self.rag_chain = rag_chain

    async def chat(self, message: str):

        response = await self.rag_chain.answer(message)
        # self.memory.save(conversation_id, message, response.answer)

        return response