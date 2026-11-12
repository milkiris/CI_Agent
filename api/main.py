from fastapi import FastAPI

from api.routes import chat, search, ingest, agent
from api.models.schemas import Chunk


from contextlib import asynccontextmanager
from fastapi import FastAPI

from core.dependencies import repository, bm25
from observability.tracing import setup_tracing

setup_tracing()


@asynccontextmanager
async def lifespan(app: FastAPI):

    # startup
    chunk_data = repository.list_chunks()
    bm25.build(chunk_data)

    yield

    # shutdown



app = FastAPI(lifespan=lifespan, 
            title="Enterprise Agent API",
            version="0.1.0",
        )



app.include_router(
    agent.router,
    prefix="/agent",
    tags=["agent"],
)

app.include_router(
    search.router,
    prefix="/search",
    tags=["Search"],
)

app.include_router(
    chat.router,
    prefix="/chat",
    tags=["Chat"],
)

app.include_router(
    ingest.router,
    prefix="/ingest",
    tags=["Ingest"],
)