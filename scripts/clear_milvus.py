from pymilvus import connections, utility

COLLECTION_NAME = "knowledge_chunks"

connections.connect(
    alias="default",
    host="localhost",
    port="19530",
)

if utility.has_collection(COLLECTION_NAME):
    utility.drop_collection(COLLECTION_NAME)
    print(f"Deleted collection: {COLLECTION_NAME}")
else:
    print(f"Collection does not exist: {COLLECTION_NAME}")

connections.disconnect("default")