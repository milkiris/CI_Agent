from FlagEmbedding import BGEM3FlagModel

class EmbeddingService:
    def __init__(self):
        self.model = BGEM3FlagModel('BAAI/bge-m3',  use_fp16=True)

    def embed(self, text: str | list[str]):
        embedding = self.model.encode(text, return_dense=True, return_sparse=False, return_colbert_vecs=False)["dense_vecs"]
        return embedding