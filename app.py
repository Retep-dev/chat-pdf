import os

# pyrefly: ignore [missing-import]
from dotenv import load_dotenv
# pyrefly: ignore [missing-import]
from openai import OpenAI

# pyrefly: ignore [missing-import]
from chat.retrieval import retrieve
# pyrefly: ignore [missing-import]
from prompt.prompt_template import (
    PROMPT_TEMPLATE
)


load_dotenv()

# print(os.getenv("OPENAI_API_KEY"))

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)


def ask_question(question):

    retrieved_docs = retrieve(question)

    context = "\n\n".join(
        retrieved_docs
    )

    prompt = PROMPT_TEMPLATE.format(
        context=context,
        question=question
    )

    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.choices[0].message.content

def main():

    print("=" * 50)
    print("PDF CHATBOT")
    print("Type 'exit' to quit")
    print("=" * 50)

    while True:

        question = input("\nYou: ")

        if question.lower() == "exit":
            break

        docs = retrieve(question)

        print("\nRetrieved Context:")
        print("-" * 50)

        for doc in docs:
            print(doc)
            print()

# def main():

#     print("=" * 50)
#     print("PDF CHATBOT")
#     print("Type 'exit' to quit")
#     print("=" * 50)

#     while True:

#         question = input("\nYou: ")

#         if question.lower() == "exit":
#             break

#         # answer = ask_question(question)

       

#         # print(f"\nBot: {answer}")


if __name__ == "__main__":
    main()