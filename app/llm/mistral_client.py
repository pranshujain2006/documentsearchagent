from typing import Union, List
from app.config.settings import MISTRAL_API_KEY, EMBEDDING_MODEL, CHAT_MODEL

# Default prompts defined locally to avoid ModuleNotFoundError
SYSTEM_PROMPT = "You are a helpful assistant that answers questions based on provided context."
USER_PROMPT = """
Context:
{context}

Question: {question}

Answer based only on the context provided:"""


def _get_client():
    """Helper to initialize the Mistral client with compatibility for different SDK versions."""
    if not MISTRAL_API_KEY:
        raise EnvironmentError("MISTRAL_API_KEY is not set.")

    try:
        from mistralai.client import Mistral
        return Mistral(api_key=MISTRAL_API_KEY)
    except (ImportError, ModuleNotFoundError):
        try:
            from mistralai import Mistral
            return Mistral(api_key=MISTRAL_API_KEY)
        except (ImportError, ModuleNotFoundError):
            raise ImportError(
                "Could not import Mistral client. Please install 'mistralai' package."
            )

def get_embedding(input_data: Union[str, List[str]]):
    """Fetches embeddings, supporting both single strings and batches (lists)."""
    client = _get_client()
    
    # Prepare input as a list regardless of single or multiple
    inputs = [input_data] if isinstance(input_data, str) else input_data

    # Handle compatibility between Mistral SDK versions
    if hasattr(client, 'embeddings') and hasattr(client.embeddings, 'create'):
        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            inputs=inputs
        )
    else:
        # Older SDK version fallback (MistralClient uses 'input')
        response = getattr(client, "embeddings")(
            model=EMBEDDING_MODEL,
            input=inputs
        )

    if isinstance(input_data, str):
        return response.data[0].embedding
    return [item.embedding for item in response.data]

def generate_answer(
    context: str,
    question: str
) -> str:

    client = _get_client()
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": USER_PROMPT.format(
                context=context,
                question=question,
            ),
        },
    ]

    # Handle compatibility between Mistral SDK versions
    if hasattr(client, 'chat') and hasattr(client.chat, 'complete'):
        response = client.chat.complete(
            model=CHAT_MODEL,
            messages=messages,
        )
    else:
        response = getattr(client, "chat")(
            model=CHAT_MODEL,
            messages=messages,
        )

    return response.choices[0].message.content
# try:
#     from app.config.settings import MISTRAL_API_KEY, EMBEDDING_MODEL, CHAT_MODEL
# except ImportError:
#     from config.settings import MISTRAL_API_KEY, EMBEDDING_MODEL, CHAT_MODEL


# def _get_client():
#     try:
#         from mistralai.client import Mistral
#     except ModuleNotFoundError:
#         return None

#     if not MISTRAL_API_KEY:
#         raise EnvironmentError("MISTRAL_API_KEY is not set. Add it to your .env or environment before using the Mistral client.")

#     return Mistral(api_key=MISTRAL_API_KEY)
