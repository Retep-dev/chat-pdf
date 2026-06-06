import os
import io
import json
import fitz
import pytesseract

from pathlib import Path
from PIL import Image
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ==========================================
# CONFIG
# ==========================================

RAW_DOCS_PATH = "1_docs/raw_docs"
CHUNK_OUTPUT_PATH = "1_docs/chunk_docs/chunks.json"

# Update this if Tesseract is installed elsewhere
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


# ==========================================
# OCR PDF EXTRACTION
# ==========================================

def extract_text_from_pdf(pdf_path):

    doc = fitz.open(pdf_path)

    print(f"Pages: {len(doc)}")

    text = ""

    for page_num in range(len(doc)):

        print(f"Processing page {page_num + 1}...")

        page = doc[page_num]

        pix = page.get_pixmap(
            matrix=fitz.Matrix(2, 2)
        )

        img_bytes = pix.tobytes("png")

        image = Image.open(
            io.BytesIO(img_bytes)
        )

        page_text = pytesseract.image_to_string(
            image
        )

        text += page_text + "\n"

    return text


# ==========================================
# CHUNKING
# ==========================================

def chunk_text(text):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        length_function=len
    )

    chunks = splitter.split_text(text)

    return chunks


# ==========================================
# SAVE CHUNKS
# ==========================================

def save_chunks(chunks, pdf_path):

    Path("1_docs/chunk_docs").mkdir(
        parents=True,
        exist_ok=True
    )

    chunk_data = []

    for index, chunk in enumerate(chunks):

        chunk_data.append({
            "id": str(index),
            "text": chunk,
             "source": pdf_path,
        })

    with open(
        CHUNK_OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            chunk_data,
            file,
            indent=4,
            ensure_ascii=False
        )


# ==========================================
# MAIN
# ==========================================

def main():

    pdf_files = [
        file
        for file in os.listdir(RAW_DOCS_PATH)
        if file.endswith(".pdf")
    ]

    if not pdf_files:
        raise Exception(
            f"No PDF found in {RAW_DOCS_PATH}"
        )

    pdf_path = os.path.join(
        RAW_DOCS_PATH,
        pdf_files[0]
    )

    print(f"\nReading PDF: {pdf_path}")

    text = extract_text_from_pdf(
        pdf_path
    )

    print("\n" + "=" * 50)
    print("TEXT EXTRACTION COMPLETE")
    print("=" * 50)

    print(
        f"\nText Length: {len(text)}"
    )

    print(
        f"\nPreview:\n{text[:1000]}"
    )

    chunks = chunk_text(text)

    save_chunks(chunks, pdf_path)

    print(
        f"\nCreated {len(chunks)} chunks"
    )

    print(
        f"Saved to: {CHUNK_OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()