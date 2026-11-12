from retrieval.bm25_search import bm25_search
from api.models.schemas import EmbeddedChunk


chunks = [
    EmbeddedChunk(
        chunk_id=1,
        text="Employees receive 20 days of annual leave.",
        embedding=[]
    ),
    EmbeddedChunk(
        chunk_id=2,
        text="Policy HR-1027 describes remote work requirements.",
        embedding=[]
    ),
    EmbeddedChunk(
        chunk_id=3,
        text="Employees must follow the company security policy.",
        embedding=[]
    ),
]


results = bm25_search(
    query="HR-1027",
    embedded_chunks=chunks,
    top_k=2
)


for result in results:
    print(
        result.chunk_id,
        result.score,
        result.text
    )
    