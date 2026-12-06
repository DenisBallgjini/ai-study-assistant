"""Multilingual E5 embeddings; load weights only when first needed."""
from functools import lru_cache

MODEL = "intfloat/multilingual-e5-small"

@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL, device="cpu")

def embed_passages(texts):
    return _model().encode(
        ["passage: " + text for text in texts],
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).tolist()

def embed_query(question):
    return _model().encode(
        "query: " + question,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).tolist()
