from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_embedding_model() -> HuggingFaceEmbeddings:
    """
    Load and cache the embedding model.
    """

    return HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def embed_text(text: str) -> list[float]:
    """
    Convert a single text into an embedding vector.
    """

    if not text.strip():
        raise ValueError("Text cannot be empty.")

    model = get_embedding_model()

    return model.embed_query(text)


def embed_documents(texts: list[str]) -> list[list[float]]:
    """
    Convert multiple texts into embedding vectors.
    """

    if not texts:
        return []

    if any(not text.strip() for text in texts):
        raise ValueError("Documents cannot contain empty text.")

    model = get_embedding_model()

    return model.embed_documents(texts)