import asyncio
import os

from data import tests
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from ragas import SingleTurnSample
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness
from sementic_search import answer_question

load_dotenv()

judge = ChatOpenAI(
    model="gpt-4o",
    base_url=os.environ["BASE_URL"],
    api_key=os.environ["API_KEY"],
)
metric = Faithfulness(llm=LangchainLLMWrapper(judge))


async def main():
    for question, _ in tests[:2]:
        answer, context = answer_question(question)

        sample = SingleTurnSample(
            user_input=question,
            retrieved_contexts=[context],
            response=answer,
        )

        score = await metric.single_turn_ascore(sample)

        print(f"\nThe question: {question}")
        print(f"\nAnswer: {answer}")
        print(f"Faithfulness: {score}")


if __name__ == "__main__":
    asyncio.run(main())
