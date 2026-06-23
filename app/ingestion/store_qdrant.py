import uuid
from qdrant_client.models import PointStruct
from qdrant_client.http.models import Distance, VectorParams
from app.config.settings import COLLECTION_NAME
from app.llm.mistral_client import get_embedding
from app.database.qdrant_client import client


def ensure_collection(collection_name: str, vector_size: int):
    try:
        collection_info = client.get_collection(collection_name=collection_name)
    except Exception as exc:
        status_code = getattr(exc, "status", None) or getattr(exc, "status_code", None)
        if status_code == 404:
            client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )
            return
        raise

    existing_size = None
    if getattr(collection_info, "config", None) is not None:
        vectors = getattr(getattr(collection_info.config, "params", None), "vectors", None)
        existing_size = getattr(vectors, "size", None)
    if existing_size is not None and existing_size != vector_size:
        raise ValueError(
            f"Collection '{collection_name}' already exists with vector size {existing_size}. "
            f"Incoming embeddings have size {vector_size}. "
            "Delete or rename the existing collection, or choose a different collection name."
        )
    return


def store_chunks(chunks, collection_name=COLLECTION_NAME):
    if not chunks:
        return

    embeddings = get_embedding(chunks)
    if not embeddings:
        raise ValueError("Embedding generation returned no vectors.")

    first_vector = embeddings[0]
    if not isinstance(first_vector, (list, tuple)):
        raise ValueError("Embedding output is invalid. Expected a list of numeric values.")

    vector_size = len(first_vector)
    if vector_size == 0:
        raise ValueError("Embedding vectors must have positive length.")

    points = [
        PointStruct(id=str(uuid.uuid4()), vector=emb, payload={"text": chunk})
        for chunk, emb in zip(chunks, embeddings)
    ]

    ensure_collection(collection_name, vector_size=vector_size)

    client.upsert(
        collection_name=collection_name,
        points=points,
    )