"""Compare lexical, dense and reranked retrieval on identical questions."""
import argparse
import json
import re
from pathlib import Path
from statistics import mean
from time import perf_counter

from rag.chunking import make_chunks
from rag.vector_store import DocumentIndex
from rag.reranker import rerank
from .metrics import metrics

STOP = {"what", "is", "the", "a", "an", "how", "does", "do", "explain", "tell", "me"}

def lexical(question, chunks, limit):
    terms = set(re.findall(r"\w+", question.lower())) - STOP
    scored = [(len(terms & set(re.findall(r"\w+", c.text.lower()))), c) for c in chunks]
    return [c.page for score, c in sorted(scored, key=lambda x: -x[0]) if score > 0][:limit]

def run(dataset, k=5, candidate_limit=12):
    if not 1 <= k <= candidate_limit:
        raise ValueError("Require 1 <= k <= candidate_limit")
    chunks = make_chunks([(p["page"], p["text"]) for p in dataset["passages"]])
    started = perf_counter()
    index = DocumentIndex(chunks)
    indexing_ms = (perf_counter() - started) * 1000
    results = {name: [] for name in ("keyword", "dense", "reranked")}
    details = []
    try:
        # Warm the models before timing; indexing cost is reported separately.
        question = dataset["questions"][0]["question"]
        rerank(question, index.search(question, limit=candidate_limit), limit=k)
        for row in dataset["questions"]:
            q, relevant = row["question"], row["relevant_pages"]
            t = perf_counter()
            keywords = lexical(q, chunks, k)
            keyword_ms = (perf_counter() - t) * 1000
            t = perf_counter()
            hits = index.search(q, limit=candidate_limit)
            dense_ms = (perf_counter() - t) * 1000
            t = perf_counter()
            ranked = rerank(q, hits, limit=k)
            reranked_ms = dense_ms + (perf_counter() - t) * 1000
            detail = {"question": q, "relevant_pages": relevant, "methods": {}}
            for name, pages, elapsed in (
                ("keyword", keywords, keyword_ms),
                ("dense", [h["page"] for h in hits[:k]], dense_ms),
                ("reranked", [h["page"] for h in ranked], reranked_ms),
            ):
                scores = {**metrics(pages, relevant, k), "latency_ms": elapsed}
                results[name].append(scores)
                detail["methods"][name] = {"pages": pages, **scores}
            details.append(detail)
    finally:
        index.close()
    return {"description": dataset["description"], "questions": len(details), "k": k,
            "candidate_limit": candidate_limit, "indexing_ms": indexing_ms,
            "summary": {name: {metric: mean(r[metric] for r in rows)
                                for metric in rows[0]} for name, rows in results.items()},
            "details": details}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--candidates", type=int, default=12)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    dataset = json.loads(Path(__file__).with_name("dataset.json").read_text(encoding="utf-8"))
    report = run(dataset, args.k, args.candidates)
    print(f"Development benchmark: {report['questions']} questions, K={args.k}")
    print(f"{'Method':<12} {'Recall':>8} {'MRR':>8} {'nDCG':>8} {'Mean ms':>10}")
    for name, scores in report["summary"].items():
        print(f"{name:<12} {scores['recall']:8.3f} {scores['mrr']:8.3f} {scores['ndcg']:8.3f} {scores['latency_ms']:10.1f}")
    print(f"Index construction (including first embedding call): {report['indexing_ms']:.1f} ms")
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

if __name__ == "__main__":
    main()
