
from functools import lru_cache
from sentence_transformers import SentenceTransformer
import chromadb

from app.config import settings


# Load the embedding model only once
@lru_cache(maxsize=1)
def get_embedding_model():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


# Create a local ChromaDB database
@lru_cache(maxsize=1)
def get_collection():
    client = chromadb.PersistentClient(path="data/chroma_db")

    return client.get_or_create_collection(
        name="medical_knowledge",
        metadata={"hnsw:space": "cosine"}
    )


# Generate embeddings locally
def embed(texts):
    model = get_embedding_model()

    vectors = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return vectors.tolist()


# Search the medical knowledge database
def search_kb(query, top_k=5):
    collection = get_collection()

    if collection.count() == 0:
        return []

    print(f"[ChromaDB] search_kb query={query!r}", flush=True)
    vector = embed([query])[0]

    result = collection.query(
        query_embeddings=[vector],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    matches = []

    for text, metadata, distance in zip(
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0]
    ):
        score = 1 - distance

        if score >= 0.30:
            matches.append({
                "page": metadata.get("page"),
                "text": text,
                "score": round(score, 3),
                "source": metadata.get("file", "Medical book")
            })

    return matches
