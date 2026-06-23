try:
    from app.database.qdrant_client import client
    from app.config.settings import COLLECTION_NAME
except ImportError:
    from database.qdrant_client import client
    from config.settings import COLLECTION_NAME


def search_chunks(query_embedding, collection_name=COLLECTION_NAME):
    results = client.query_points(
        collection_name=collection_name,
        query=query_embedding,
        limit=5,
        with_payload=True,
        with_vectors=False,
    )

    return getattr(results, "points", results)