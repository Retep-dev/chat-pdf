import chromadb

client = chromadb.PersistentClient(
    path="2_database/chroma_db"
)

collection = client.get_collection(
    "pdf_collection"
)

print(collection.count())