import fitz
import pytesseract
from PIL import Image
import io

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

doc = fitz.open("1_docs/raw_docs/raw_doc.pdf")

# Try page 2 (index 1)
page = doc[1]

pix = page.get_pixmap(
    matrix=fitz.Matrix(2, 2)
)

image = Image.open(
    io.BytesIO(pix.tobytes("png"))
)

text = pytesseract.image_to_string(image)

print(text)