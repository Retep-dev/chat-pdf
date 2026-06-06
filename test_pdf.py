import fitz

pdf_path = "1_docs/raw_docs/raw_doc.pdf"

doc = fitz.open(pdf_path)

print("Pages:", len(doc))

for i in range(len(doc)):
    text = doc[i].get_text()

    print(
        f"Page {i+1}: {len(text)} characters"
    )