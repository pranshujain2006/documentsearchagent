from app.llm.mistral_client import get_embedding, generate_answer
from app.retrieval.search_qdrant import search_chunks
from app.retrieval.build_context import build_context


def ask_question(question: str) -> str:
    query_embedding = get_embedding(question)
    results = search_chunks(query_embedding)
    context = build_context(results)
    answer = generate_answer(context, question)
    return answer
