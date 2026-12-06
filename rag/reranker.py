"""Multilingual cross-encoder reranking, loaded on demand."""
from functools import lru_cache

MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(MODEL, device="cpu", max_length=512)

def rerank(question, hits, limit=4):
    if limit < 1:
        raise ValueError("limit must be positive")
    if not hits:
        return []
    scores = _model().predict([(question, hit["text"]) for hit in hits])
    ranked = [
        {**hit, "rerank_score": float(score)}
        for hit, score in zip(hits, scores, strict=True)
    ]
    return sorted(ranked, key=lambda hit: hit["rerank_score"], reverse=True)[:limit]
