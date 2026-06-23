import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))

from fastapi.testclient import TestClient
from app.main import app
from pypdf import PdfWriter
import io

client = TestClient(app)

# Create a minimal PDF
writer = PdfWriter()
writer.add_blank_page(width=72, height=72)
buf = io.BytesIO()
writer.write(buf)
buf.seek(0)

files = {"file": ("test.pdf", buf.read(), "application/pdf")}
response = client.post("/upload", files=files)
print("UPLOAD STATUS", response.status_code)
print(response.text)

if response.status_code == 200:
    q_response = client.post("/ask", json={"question": "What is this document about?"})
    print("ASK STATUS", q_response.status_code)
    print(q_response.text)
