from pathlib import Path
path = Path('app/ingestion/__init__.py')
path.write_text('''"""Ingestion package for document loading, chunking, and Qdrant storage."""

from .chunk_document import create_chunks
from .load_document import load_pdf
from .store_qdrant import store_chunks

__all__ = ["create_chunks", "load_pdf", "store_chunks"]
''')
print('rewrote', path)
