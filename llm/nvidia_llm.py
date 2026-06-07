import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    api_key=os.getenv("NVIDIA_API_KEY"),
    base_url="https://integrate.api.nvidia.com/v1"
)


def generate_answer(context: str, question: str):

    prompt = f"""
You are a helpful assistant that answers strictly from the provided context.

If the answer is not in the context, say "I don't know based on the document."

Context:
{context}

Question:
{question}

Answer clearly and directly:
"""

    response = client.chat.completions.create(
        model="meta/llama-3.1-70b-instruct",
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.2
    )

    return response.choices[0].message.content