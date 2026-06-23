import sys
from pathlib import Path
from fastapi import FastAPI

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.api.chat import router
if __name__ == "__main__":
    ...
app = FastAPI()

app.include_router(router)


@app.get("/")
def home():

    return {
        "message": "RAG Agent Running"
    }