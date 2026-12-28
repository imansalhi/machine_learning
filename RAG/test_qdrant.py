from pathlib import Path

from data import tests
from qdrant_client import QdrantClient, models
from sementic_search import doc_vectors, documents, generate_answer, model, source


def main():
    collection = "guide"
    top_k = 2
    hit_count = 0
    selected_tests = tests[:3]
    storage_path = Path(__file__).resolve().with_name("qdrant_store")
    if len(documents) != len(doc_vectors):
        raise ValueError(
            "The number of guide lines does not equal the number of vectors."
        )
    qdrant = QdrantClient(path=storage_path)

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
                models.PointStruct(
                    id=i,
                    vector=vector.tolist(),
                    payload={"source": source.name, "text": text},
                )
                for i, (text, vector) in enumerate(
                    zip(documents, doc_vectors),
                    start=1,
                )
            ],
        )

        for question, expected_chunk in selected_tests:
            query_vector = model.encode(
                f"query: {question}",
                normalize_embeddings=True,
            )

            hits = qdrant.query_points(
                collection_name=collection,
                query=query_vector.tolist(),
                limit=top_k,
                with_payload=True,
            ).points

            retrieved_ids = [hit.id for hit in hits]
            found = expected_chunk in retrieved_ids
            hit_count += int(found)

            print(f"\nQuestion: {question}")
            print(f"Expected: {expected_chunk} | Qdrant: {retrieved_ids}")
            print(f"Retriever: {'PASS' if found else 'MISS'}")
            context_parts = []
            for hit in hits:
                payload = hit.payload
                if payload is None:
                    raise RuntimeError(
                        f"Chunk {hit.id} was returned without a payload."
                    )
                context_parts.append(
                    f"[{payload['source']} | Chunk {hit.id}]\n{payload['text']}"
                )
            context = "\n\n".join(context_parts)

            answer = generate_answer(question, context)
            print(f"Answer: {answer}")

        print(f"\nHit@{top_k}: {hit_count}/{len(selected_tests)}")

    finally:
        qdrant.close()


if __name__ == "__main__":
    main()
