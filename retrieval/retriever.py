class Retriever:
    def __init__(self, embedder, vector_store, top_k=5):
        self.embedder = embedder
        self.vector_store = vector_store
        self.top_k = top_k

    def retrieve(self, query):
        query_embedding = self.embedder.embed([query])[0]
        return self.vector_store.search(query_embedding, self.top_k)
