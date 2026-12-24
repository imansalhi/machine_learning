import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer

load_dotenv()


client = OpenAI(base_url=os.getenv("BASE_URL"), api_key=os.getenv("API_KEY"))

source = Path(__file__).with_name("guide.txt")

guide = source.read_text(encoding="utf-8")

documents = [chunk.strip() for chunk in guide.split("\n\n") if chunk.strip()]


query = "هزینهٔ ارسال چقدره؟"

# query = "چطور سفارشم رو پس بدم؟"


model = SentenceTransformer("intfloat/multilingual-e5-small")

doc_vectors = model.encode(
    [f"passage: {text}" for text in documents], normalize_embeddings=True
)

query_vectors = model.encode(f"query: {query}", normalize_embeddings=True)

scores = doc_vectors @ query_vectors
ranking = scores.argsort()[::-1]

print(f"Query: {query}")

for rank, i in enumerate(ranking, start=1):
    print(
        f"{rank}. Score: {scores[i]:.3f} | Source: {source.name} | Chunk: {i + 1} | {documents[i]}"
    )

top_k = 2
context = "\n\n".join(
    f"[{source.name} | Chunk {i + 1}]\n{documents[i]}" for i in ranking[:top_k]
)

print(f"\nContext for the language model:\n{context}")

prompt = f"""فقط بر اساس متن زیر به سؤال جواب بده.
اگر متن اطلاعات کافی ندارد، بگو «در متن اطلاعات کافی نیست».
اگر جواب دادی، نام فایل و شمارهٔ تکه را هم ذکر کن.

متن:
{context}

سؤال: {query}
"""

# print(f"\nPrompt for the language model:\n{prompt}")


response = client.chat.completions.create(
    model="gpt-4o",  # مدل نمونه در راهنمای رسمی
    messages=[{"role": "user", "content": prompt}],
)

print("\nپاسخ مدل:")
print(response.choices[0].message.content)
