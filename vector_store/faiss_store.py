import faiss
import numpy as np

class FaissStore:
    def __init__(self, dim: int):
        self.index = faiss.IndexFlatL2(dim)
        self.texts = []
        self.metadata = []

    def add(self, embeddings, texts, metadata):
        self.index.add(np.array(embeddings).astype("float32"))
        self.texts.extend(texts)
        self.metadata.extend(metadata)

    def search(self, query_embedding, top_k=5):
        distances, indices = self.index.search(
            np.array([query_embedding]).astype("float32"), top_k
        )

        results = []
        for idx, dist in zip(indices[0], distances[0]):
            results.append({
                "text": self.texts[idx],
                "metadata": self.metadata[idx],
                "score": float(dist)
            })

        return results
    def save(self, path):
        faiss.write_index(self.index, f"{path}.index")

    def load(self, path):
        self.index = faiss.read_index(f"{path}.index")
