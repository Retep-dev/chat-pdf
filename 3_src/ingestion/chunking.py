from pathlib import Path
# pyrefly: ignore [missing-import]
from pypdf import PdfReader
# pyrefly: ignore [missing-import]
from langchain_text_splitters import RecursiveCharacterTextSplitter
import json


RAW_DOCS_PATH = "docs/raw_docs"
CHUNK_OUTPUT_PATH = "docs/chunk_docs/chunks.json"


def extract_text_from_pdf(pdf_path):
    reader = PdfReader(pdf_path)

    text = ""

    for page in reader.pages:
        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text


def chunk_text(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )

    return splitter.split_text(text)


def save_chunks(chunks):
    chunk_data = []

    for index, chunk in enumerate(chunks):
        chunk_data.append({
            "id": str(index),
            "text": chunk
        })

    Path("docs/chunk_docs").mkdir(parents=True, exist_ok=True)

    with open(CHUNK_OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(chunk_data, file, indent=4, ensure_ascii=False)


def main():

    pdf_files = [
        file for file in os.listdir(RAW_DOCS_PATH)
        if file.endswith(".pdf")
    ]

    if not pdf_files:
        raise Exception("No PDF found in docs/raw_docs")

    pdf_path = os.path.join(
        RAW_DOCS_PATH,
        pdf_files[0]
    )

    print(f"Reading: {pdf_path}")

    text = extract_text_from_pdf(pdf_path)

    chunks = chunk_text(text)

    save_chunks(chunks)

    print(f"Created {len(chunks)} chunks")


if __name__ == "__main__":
    import os
    main()