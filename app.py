import os
from dotenv import load_dotenv

from chat.retrieval import retrieve
from llm.nvidia_llm import generate_answer

load_dotenv()


def ask_question(question: str):

    # 1. Retrieve relevant chunks
    docs = retrieve(question)

    # 2. Build context
    context = "\n\n".join(docs)

    # 3. Send to NVIDIA LLM
    answer = generate_answer(context, question)

    return answer


def main():

    print("=" * 50)
    print("PDF CHATBOT (NVIDIA VERSION)")
    print("Type 'exit' to quit")
    print("=" * 50)

    while True:

        question = input("\nYou: ")

        if question.lower() == "exit":
            break

        # 1. Get answer
        answer = ask_question(question)

        # 2. Print answer
        print("\nBot:")
        print("-" * 50)
        print(answer)
        print("-" * 50)


if __name__ == "__main__":
    main()