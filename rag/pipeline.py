"""Compose retrieval, reranking and grounded generation."""
from .reranker import rerank
from .generator import generate_answer

def answer_question(index, question, candidate_limit=12, final_limit=5, use_reranking=True):
    if not question.strip():
        raise ValueError("Question must not be empty")
    candidates = index.search(question, limit=candidate_limit)
    hits = rerank(question, candidates, limit=final_limit) if use_reranking else candidates[:final_limit]
    return generate_answer(question, hits)
