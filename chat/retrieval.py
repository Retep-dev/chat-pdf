# pyrefly: ignore [missing-import]
import chromadb

# pyrefly: ignore [missing-import]
from sentence_transformers import SentenceTransformer


DB_PATH = "2_database/chroma_db"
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


# def retrieve(query, k=4):

#     query_embedding = model.encode(
#         query
#     ).tolist()

#     results = collection.query(
#         query_embeddings=[query_embedding],
#         n_results=k
#     )

#     return results["documents"][0]
def keyword_fallback(query, chunks):

    query_lower = query.lower()

    if "who wrote" in query_lower:

        for chunk in chunks:
            if "by" in chunk["text"].lower():
                return [chunk["text"]]

    return None

def retrieve(query, chunks=None, k=5):

    # STEP 1: keyword shortcut
    if chunks:
        fallback = keyword_fallback(query, chunks)
        if fallback:
            return fallback

    # STEP 2: normal vector search
    query_embedding = model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=k,
        include=["documents", "distances", "metadatas"]
    )

    return results["documents"][0]