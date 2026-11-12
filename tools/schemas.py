# tools/schemas.py
from api.models.schemas import SearchResult
from tools.base import BaseTool
from pydantic import BaseModel, Field

########################
# Search
########################

class SearchKnowledgeBaseArgs(BaseModel):
    query: str = Field(
        min_length=1,
        description="Natural-language query used to search the enterprise knowledge base."
    )
    
    top_k: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Maximum number of relevant chunks to return."
    )

class SearchKnowledgeBaseResult(BaseModel):
    results: list[SearchResult]

########################
# List Document
########################

class DocumentSummary(BaseModel):
    document_id: str
    filename: str

class ListDocumentsArgs(BaseModel):
    pass

class ListDocumentsResult(BaseModel):
    documents: list[DocumentSummary]


########################
# Document Meta
########################

class GetDocumentMetadataArgs(BaseModel):
    document_id: str = Field(
        min_length=1,
        description="Unique identifier of the document."
    )
    
class DocumentMetadata(BaseModel):
    document_id: str
    filename: str
    checksum: str
    chunk_count: int | None = None


class GetDocumentMetadataResult(BaseModel):
    document: DocumentMetadata