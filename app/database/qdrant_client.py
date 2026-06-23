from qdrant_client import QdrantClient
from app.config.settings import QDRANT_URL, QDRANT_API_KEY
from app.database.qdrant_connection import qdrant_is_reachable

if not QDRANT_URL or not str(QDRANT_URL).strip():
    raise RuntimeError(
        "QDRANT_URL is not set. Configure it in .env (e.g. http://localhost:6333)."
    )

if not qdrant_is_reachable():
    print(f"Warning: Qdrant is not reachable at {QDRANT_URL}. Connectivity will be checked on demand.")

client_kwargs = {"url": QDRANT_URL}
if QDRANT_API_KEY:
    client_kwargs["api_key"] = QDRANT_API_KEY

client = QdrantClient(**client_kwargs)
