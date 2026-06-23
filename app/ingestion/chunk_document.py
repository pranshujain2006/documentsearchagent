def create_chunks(text):
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
    except ModuleNotFoundError as exc:
        raise ImportError(
            "Missing dependency 'langchain_text_splitters'. Install it with `pip install langchain-text-splitters` "
            "to enable document chunking."
        ) from exc


    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    return splitter.split_text(text)