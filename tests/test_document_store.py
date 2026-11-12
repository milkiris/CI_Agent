from api.models.schemas import EmbeddedChunk
from storage.document_store import DocumentStore


def test_document_store_add_and_get():

    store = DocumentStore()

    chunks = [
        EmbeddedChunk(
            chunk_id=1,
            text="Employees receive 20 days of annual leave every year.",
            embedding=[0.1, 0.2, 0.3]
        ),
        EmbeddedChunk(
            chunk_id=2,
            text="Remote employees may work from home three days per week.",
            embedding=[0.4, 0.5, 0.6]
        ),
    ]

    store.add(chunks)

    stored_chunks = store.get_all()

    assert len(stored_chunks) == 2

    assert stored_chunks[0].chunk_id == 1
    assert stored_chunks[0].text == (
        "Employees receive 20 days of annual leave every year."
    )

    assert stored_chunks[1].chunk_id == 2

def test_document_store_add_multiple_times():

    store = DocumentStore()

    chunk1 = EmbeddedChunk(
        chunk_id=1,
        text="Annual leave policy.",
        embedding=[0.1, 0.2]
    )

    chunk2 = EmbeddedChunk(
        chunk_id=2,
        text="Remote work policy.",
        embedding=[0.3, 0.4]
    )

    store.add([chunk1])
    store.add([chunk2])

    stored_chunks = store.get_all()

    assert len(stored_chunks) == 2
    assert stored_chunks[0].chunk_id == 1
    assert stored_chunks[1].chunk_id == 2

def test_document_store_clear():

    store = DocumentStore()

    chunks = [
        EmbeddedChunk(
            chunk_id=1,
            text="Annual leave policy.",
            embedding=[0.1, 0.2]
        )
    ]

    store.add(chunks)

    assert len(store.get_all()) == 1

    store.clear()

    assert len(store.get_all()) == 0
    
if __name__ == "__main__":
    test_document_store_add_and_get()
    test_document_store_add_multiple_times()
    test_document_store_clear()
    