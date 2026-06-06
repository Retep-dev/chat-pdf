import json
# pyrefly: ignore [missing-import]
import chromadb

# pyrefly: ignore [missing-import]
from sentence_transformers import SentenceTransformer


CHUNK_FILE = "1_docs/chunk_docs/chunks.json"
DB_PATH = "2_database/chroma_db"
COLLECTION_NAME = "pdf_collection"


model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


client = chromadb.PersistentClient(
    path=DB_PATH
)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME
)


def load_chunks():
    with open(
        CHUNK_FILE,
        "r",
        encoding="utf-8"
    ) as file:
        return json.load(file)


def store_embeddings():

    chunks = load_chunks()

    existing_ids = set(
        collection.get()["ids"]
    )

    for chunk in chunks:

        if chunk["id"] in existing_ids:
            continue

        embedding = model.encode(
            chunk["text"]
        ).tolist()

        collection.add(
            ids=[chunk["id"]],
            documents=[chunk["text"]],
            embeddings=[embedding],
            metadatas=[{"source": chunk.get("source", "")}]
        )

    print("Embeddings stored successfully")


if __name__ == "__main__":
    store_embeddings()