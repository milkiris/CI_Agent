# TODO：
# 全部删掉
from api.models.schemas import EmbeddedChunk

class DocumentStore:
    def __init__(self):
        self.embedded_chunks: list[EmbeddedChunk] = []

    def add(self, chunks: list[EmbeddedChunk]):
        self.embedded_chunks.extend(chunks)

    def get_all(self) -> list[EmbeddedChunk]:
        return self.embedded_chunks

    def clear(self):
        self.embedded_chunks.clear()