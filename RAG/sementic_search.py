import os
import re
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

load_dotenv()


client = OpenAI(base_url=os.getenv("BASE_URL"), api_key=os.getenv("API_KEY"))

source = Path(__file__).with_name("guide.txt")

guide = source.read_text(encoding="utf-8")

documents = [chunk.strip() for chunk in guide.split("\n\n") if chunk.strip()]


def tokenize(text):
    text = text.replace("ي", "ی").replace("ك", "ک")
    text = text.replace("\u200c", " ")
    text = re.sub(r"[\u064b-\u065f]", "", text)
    return re.findall(r"[^\W_]+", text)


bm25 = BM25Okapi([tokenize(chunk) for chunk in documents])


def rank_keywords(question):
    scores = bm25.get_scores(tokenize(question))
    ranking = np.argsort(-scores, kind="stable")
    return ranking, scores


model = SentenceTransformer("intfloat/multilingual-e5-small")


cache = source.with_name("guide_vectors.npy")

if cache.exists() and cache.stat().st_mtime_ns >= source.stat().st_mtime_ns:
    doc_vectors = np.load(cache, allow_pickle=False)
    print("read from cache")
else:
    doc_vectors = model.encode(
        [f"passage: {text}" for text in documents], normalize_embeddings=True
    )
    np.save(cache, doc_vectors)
    print("read from disk and cache created")


def testing(ranker):
    tests = [
        ("چطور سفارشم رو پس بدم؟", 1),
        ("تا چند روز بعد از تحویل می‌تونم کالا رو پس بدم؟", 1),
        ("کد رهگیری سفارش رو چطور می‌گیرم؟", 2),
        ("می‌تونم با کارت بانکی پرداخت کنم؟", 3),
        ("سفارشم هنوز ارسال نشده، چطور لغوش کنم؟", 4),
        ("هنوز بسته رو نفرستادین؛ می‌خوام سفارشم رو کنسل کنم. از کجا؟", 4),
        ("هنوز بسته رو نفرستادین؛ می‌خوام سفارشم رو لغو کنم. از کجا؟", 4),
        ("بسته دیروز به دستم رسید و نمی‌خوامش. باید چیکار کنم؟", 1),
    ]

    top_k = 2
    hits = 0

    for question, expected_chunk in tests:
        ranking, scores = ranker(question)
        retrieved = [int(i) + 1 for i in ranking[:top_k]]

        hit = expected_chunk in retrieved
        hits += int(hit)
        print(f"{'OK' if hit else 'MISS'} | {question}")
        print(f"  انتظار: {expected_chunk} | دو نتیجهٔ اول: {retrieved}")
        if not hit:
            for rank, i in enumerate(ranking, start=1):
                print(f"  رتبهٔ {rank}: Chunk {i + 1} | امتیاز: {scores[i]:.3f}")

    print(f"\nHit@{top_k}: {hits}/{len(tests)}")


def rank_chunks(question):
    query_vector = model.encode(f"query: {question}", normalize_embeddings=True)
    scores = doc_vectors @ query_vector
    ranking = scores.argsort()[::-1]
    return ranking, scores


def answer_question(query):
    ranking, scores = rank_chunks(query)
    print("ranking:", ranking)
    print(f"Query: {query}")

    for rank, i in enumerate(ranking, start=1):
        print(
            f"{rank}. Score: {scores[i]:.3f} | Source: {source.name} | Chunk: {i + 1} | {documents[i]}"
        )

    top_k = 2
    context = "\n\n".join(
        f"[{source.name} | Chunk {i + 1}]\n{documents[i]}" for i in ranking[:top_k]
    )

    prompt = f"""فقط بر اساس متن زیر به سؤال جواب بده.
    اگر متن اطلاعات کافی ندارد، بگو «در متن اطلاعات کافی نیست».
    اگر جواب دادی، نام فایل و شمارهٔ تکه را هم ذکر کن.

    متن:
    {context}

    سؤال: {query}
    """

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content


def rank_hybrid(question, k=60):
    e5_ranking, _ = rank_chunks(question)
    bm25_ranking, _ = rank_keywords(question)

    scores = np.zeros(len(documents), dtype=float)
    for ranking in (e5_ranking, bm25_ranking):
        for rank, i in enumerate(ranking, start=1):
            scores[i] += 1 / (k + rank)

    return np.argsort(-scores, kind="stable"), scores


if __name__ == "__main__":
    question = "چطور سفارشم رو پس بدم؟"

    for name, ranker in [
        ("E5", rank_chunks),
        ("BM25", rank_keywords),
        ("Hybrid", rank_hybrid),
    ]:
        ranking, scores = ranker(question)
        print(f"\n{name}")
        for i in ranking[:2]:
            print(f"Chunk {i + 1} | score={scores[i]:.4f}")

    while True:
        query = input("ask question and for exit type <exit>:")
        if query.lower() == "exit":
            break
        if query:
            print("answer is:", answer_question(query))
