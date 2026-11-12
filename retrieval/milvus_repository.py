# retrieval/milvus_repository.py

from pymilvus import MilvusClient, DataType
from api.models.schemas import EmbeddedChunk, SearchResult,Chunk
import numpy as np

class MilvusRepository:
    def __init__(self, uri: str, collection_name: str = "knowledge_chunks",):
        self.client = MilvusClient(uri=uri)
        self.COLLECTION = collection_name
        self._ensure_collection()
        
    def _ensure_collection(self):
        # 跟SQL差不多，创建表

        if not self.client.has_collection(self.COLLECTION):

            schema = MilvusClient.create_schema(
                auto_id=False,
                enable_dynamic_field=False,
            )

            schema.add_field(
                field_name="chunk_id",
                datatype=DataType.VARCHAR,
                max_length=64,
                is_primary=True,
            )

            schema.add_field(
                field_name="document_id",
                datatype=DataType.VARCHAR,
                max_length=64,
            )

            schema.add_field(
                field_name="filename",
                datatype=DataType.VARCHAR,
                max_length=512,
            )

            schema.add_field(
                field_name="checksum",
                datatype=DataType.VARCHAR,
                max_length=64,
            )

            schema.add_field(
                field_name="page",
                datatype=DataType.INT64,
            )

            schema.add_field(
                field_name="text",
                datatype=DataType.VARCHAR,
                max_length=65535,
            )

            schema.add_field(
                field_name="embedding",
                datatype=DataType.FLOAT_VECTOR,
                dim=1024,
            )

            self.client.create_collection(
                collection_name=self.COLLECTION,
                schema=schema,
            ) 

            index_params = self.client.prepare_index_params()

            index_params.add_index(
                field_name="embedding",
                index_type="AUTOINDEX",
                metric_type="COSINE",
            )

            self.client.create_index(
                collection_name=self.COLLECTION,
                index_params=index_params,
            )

        self.client.load_collection(collection_name=self.COLLECTION)

    async def add_chunks(self, embedded_chunks: list[EmbeddedChunk], checksum: str):
        rows = []
        for chunk in embedded_chunks:
            rows.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "filename": chunk.filename,
                    "page": chunk.page,
                    "text": chunk.text,
                    "checksum": checksum,
                    "embedding": chunk.embedding,
                }
            )

        self.client.insert(collection_name=self.COLLECTION, data=rows)
        self.client.flush(collection_name=self.COLLECTION)
    
    # duplicate detection
    # 给一个 checksum，去Milvus里查询knowledge_chunks里有没有这个checksum
    def document_exists(self, checksum: str) -> bool:
        results = self.client.query(
            collection_name=self.COLLECTION,
            filter=f'checksum == "{checksum}"',
            output_fields=["document_id"],
            limit=1,
        )

        return len(results) > 0
    
    async def dense_search(self, query_embedding: list[float], top_k: int = 20) -> list[SearchResult]:
        query_embedding = np.asarray(
                query_embedding,
                dtype=np.float32,
            ).tolist()
        
        results = self.client.search(
                collection_name=self.COLLECTION,
                data=[query_embedding],
                anns_field="embedding",
                limit=top_k,
                output_fields=[
                    "document_id",
                    "filename",
                    "page",
                    "text",
                ],
            )
        # print("MILVUS RAW RESULTS:", results)
        
        if not results:
            return []

        if not results[0]:
            return []
        
        search_results = []
        for hit in results[0]:
            entity = hit["entity"]
            search_results.append(
                SearchResult(
                    chunk_id=hit["chunk_id"],
                    document_id=entity["document_id"],
                    text=entity["text"],
                    filename=entity["filename"],
                    page=entity["page"],
                    score=float(hit["distance"]),
                )
            )
        
        

        return search_results
    
    def list_chunks(self):
        rows = self.client.query(
            collection_name=self.COLLECTION,
            filter="",
            output_fields=[
                "chunk_id",
                "document_id",
                "filename",
                "page",
                "text",
            ],
            limit=10000,
        )
        
        return [
            Chunk.model_validate(row)
            for row in rows
        ]
        
    async def list_documents(self):
        
        rows = self.client.query(
            collection_name=self.COLLECTION,
            filter="",
            output_fields=[
                "document_id",
                "filename",
            ],
            limit=10000,
        )

        documents = {}

        for row in rows:
            document_id = row["document_id"]

            if document_id not in documents:
                documents[document_id] = {
                    "document_id": document_id,
                    "filename": row["filename"],
                }

        return list(documents.values())
    
    async def get_document_metadata(self, document_id: str):
        
        rows = self.client.query(
            collection_name=self.COLLECTION,
            filter=f'document_id == "{document_id}"',
            output_fields=[
                "document_id",
                "filename",
                "checksum",
                "page",
            ],
            limit=1000,
        )

        if not rows:
            return None

        # pages = [
        #     row["page"]
        #     for row in rows
        #     if row.get("page") is not None
        # ]

        return {
            "document_id": rows[0]["document_id"],
            "filename": rows[0]["filename"],
            "checksum": rows[0].get("checksum"),
            "chunk_count": len(rows),
        }