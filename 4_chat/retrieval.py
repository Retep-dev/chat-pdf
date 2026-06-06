# pyrefly: ignore [missing-import]
import chromadb

# pyrefly: ignore [missing-import]
from sentence_transformers import SentenceTransformer


DB_PATH = "database/chroma_db"
COLLECTION_NAME = "pdf_collection"


model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


client = chromadb.PersistentClient(
    path=DB_PATH
)

collection = client.get_collection(
    COLLECTION_NAME
)


def retrieve(query, k=4):

    query_embedding = model.encode(
        query
    ).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=k
    )

    return results["documents"][0]