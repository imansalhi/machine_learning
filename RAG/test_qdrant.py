from data import tests
from qdrant_client import QdrantClient, models
from sementic_search import doc_vectors, documents, generate_answer, model, source


def main():
    collection = "guide"
    top_k = 2
    hit_count = 0

    qdrant = QdrantClient(":memory:")

    try:
        qdrant.create_collection(
            collection_name=collection,
            vectors_config=models.VectorParams(
                size=doc_vectors.shape[1],
                distance=models.Distance.COSINE,
            ),
        )

        qdrant.upsert(
            collection_name=collection,
            points=[
                models.PointStruct(id=i, vector=vector.tolist())
                for i, vector in enumerate(doc_vectors, start=1)
            ],
        )

        for question, expected_chunk in tests:
            query_vector = model.encode(
                f"query: {question}",
                normalize_embeddings=True,
            )

            hits = qdrant.query_points(
                collection_name=collection,
                query=query_vector.tolist(),
                limit=top_k,
            ).points

            retrieved_ids = [hit.id for hit in hits]
            found = expected_chunk in retrieved_ids
            hit_count += int(found)

            print(f"\nQuestion: {question}")
            print(f"Expected: {expected_chunk} | Qdrant: {retrieved_ids}")
            print(f"Retriever: {'PASS' if found else 'MISS'}")

            context = "\n\n".join(
                f"[{source.name} | Chunk {hit.id}]\n{documents[hit.id - 1]}"
                for hit in hits
            )

            answer = generate_answer(question, context)
            print(f"Answer: {answer}")

        print(f"\nHit@{top_k}: {hit_count}/{len(tests)}")

    finally:
        qdrant.close()


if __name__ == "__main__":
    main()
