# Quick test to exercise store_chunks end-to-end without external embedding dependency
import sys
import os
# Ensure project root is on sys.path when running this script directly
ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
	sys.path.insert(0, ROOT)

from app.ingestion import store_qdrant
from app.database.qdrant_client import client

# Monkeypatch get_embedding to return a fixed-size vector
store_qdrant.get_embedding = lambda text: [0.0] * 8

TEST_COLLECTION = "test_auto_collection"

print('collection exists before:', store_qdrant.collection_exists(TEST_COLLECTION))

store_qdrant.store_chunks(["first chunk", "second chunk"], collection_name=TEST_COLLECTION)

print('stored chunks')
cols = client.get_collections()
print('collections:', [c.name for c in cols.collections])
