"""Binary page-level retrieval metrics (deduplicated ranked pages)."""
import math

def metrics(ranked_pages, relevant_pages, k=5):
    if k < 1:
        raise ValueError("k must be positive")
    relevant = set(relevant_pages)
    if not relevant:
        raise ValueError("At least one relevant page is required")
    ranked = list(dict.fromkeys(ranked_pages))[:k]
    gains = [int(page in relevant) for page in ranked]
    recall = sum(gains) / len(relevant)
    reciprocal = next((1 / (i + 1) for i, g in enumerate(gains) if g), 0.0)
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return {"recall": recall, "mrr": reciprocal, "ndcg": dcg / ideal}
