from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer


class RagService:
    storage_path = Path(__file__).resolve().with_name("qdrant_store")
    collection = "guide"

    def __init__(self):
        self.model = SentenceTransformer("intfloat/multilingual-e5-small")
        self.qdrant = QdrantClient(path=self.storage_path)
        self.source = Path(__file__).with_name("guide.txt")

    def retrieve(self, question, *, top_k=2):
        query_vector = self.model.encode(
            f"query: {question}",
            normalize_embeddings=True,
        )
        return self.qdrant.query_points(
            collection_name=self.collection,
            query=query_vector.tolist(),
            limit=top_k,
            with_payload=True,
        ).points

    def documents(self):
        guide = self.source.read_text(encoding="utf-8")
        return [chunk.strip() for chunk in guide.split("\n\n") if chunk.strip()]

    def doc_vectors(self):
        cache = self.source.with_name("guide_vectors.npy")

        if (
            cache.exists()
            and cache.stat().st_mtime_ns >= self.source.stat().st_mtime_ns
        ):
            doc_vectors = np.load(cache, allow_pickle=False)
            print("read from cache")
            return doc_vectors
        else:
            doc_vectors = self.model.encode(
                [f"passage: {text}" for text in self.documents()],
                normalize_embeddings=True,
            )
            np.save(cache, doc_vectors)
            print("read from disk and cache created")
            return doc_vectors

    def create_collection(self):
        if self.qdrant.collection_exists(self.collection):
            return

        documents = self.documents()
        vectors = self.doc_vectors()

        if not documents or len(documents) != len(vectors):
            raise ValueError("Expected one vector per document and a non-empty guide.")

        self.qdrant.create_collection(
            collection_name=self.collection,
            vectors_config=models.VectorParams(
                size=vectors.shape[1],
                distance=models.Distance.COSINE,
            ),
        )

        self.qdrant.upsert(
            collection_name=self.collection,
            points=[
                models.PointStruct(
                    id=i,
                    vector=vector.tolist(),
                    payload={"source": self.source.name, "text": text},
                )
                for i, (text, vector) in enumerate(zip(documents, vectors), start=1)
            ],
        )

    def close(self):
        self.qdrant.close()
