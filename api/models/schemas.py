# api/models/schemas.py
from pydantic import BaseModel, Field
from datetime import datetime

class ChatRequest(BaseModel):
    conversation_id:str
    message: str

class SearchRequest(BaseModel):
    query: str
    
    
class IngestRequest(BaseModel):
    content: str

class Document(BaseModel):
    document_id: str
    filename: str
    source: str
    checksum: str    # checksum（校验和） 是一种用于验证模型文件完整性和正确性的数字指纹。
    created_at: datetime
    
class Chunk(BaseModel):
    chunk_id: str
    document_id: str
    filename: str | None = None
    page: int | None
    text: str
    
class EmbeddedChunk(Chunk):
    embedding: list[float]

# class SearchResult(BaseModel):
#     chunk_id: int
#     text: str
#     score: float
    

class SearchResult(BaseModel):
    chunk_id: str
    document_id: str
    text: str
    score: float
    filename: str | None
    page: int | None


class RAGResponse(BaseModel):
    answer: str
    sources: list[SearchResult]
    

class AgentRequest(BaseModel):
    conversation_id: str = Field(
        min_length=1,
        max_length=128,
    )
    message: str = Field(
        min_length=1,
    )