# services/ingest_service.py

# from retrieval.embedding import EmbeddingService
import uuid
from datetime import datetime, timezone
from pathlib import Path

from ingestion.pdf_parser import parse_pdf
from ingestion.checksum import calculate_sha256
from api.models.schemas import Document, EmbeddedChunk,Chunk
from retrieval.chunking import pages_to_chunks


class IngestService:
    def __init__(self, repository, embedding_service, bm25_index):
        self.repository = repository
        self.embedding_service = embedding_service
        self.bm25_index = bm25_index

    async def ingest_pdf(self, file_path: str, filename: str | None = None):
        checksum = calculate_sha256(file_path)

        # 1. duplicate detection
        if self.repository.document_exists(checksum):
            return {"status": "already_exists"}

        # 2. Document
        document_id = str(uuid.uuid4())
        
        filename = filename or Path(file_path).name

        document = Document(
            document_id=document_id,
            filename=filename,
            source=file_path,
            checksum=checksum,
            created_at=datetime.now(timezone.utc),
        )

        # 3. parse PDF
        pages = parse_pdf(file_path)

        # 4. chunk
        chunks = pages_to_chunks(document_id=document.document_id, filename=document.filename, pages=pages)

        # 5. embedding
        embedded_chunks = []
        texts = [chunk.text for chunk in chunks]
        embeddings = self.embedding_service.embed(texts)
        
        for chunk, embedding in zip(chunks, embeddings):
            embedded_chunks.append(
                EmbeddedChunk(
                    **chunk.model_dump(),
                    embedding=embedding,
                )
            )

        # 6. persistent insert
        await self.repository.add_chunks(embedded_chunks, checksum=document.checksum)

        # 7. rebuild BM25 from persistent chunks
        all_chunks_data = self.repository.list_chunks()
        self.bm25_index.build(all_chunks_data)

        return {"status": "success", "document_id": document.document_id, "chunks": len(embedded_chunks)}