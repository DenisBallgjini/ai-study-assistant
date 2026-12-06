import json
from types import SimpleNamespace
from rag import reranker, pipeline
from rag.generator import generate_answer, NO_ANSWER

HITS = [{"id": 0, "page": 2, "text": "flowers", "score": .9},
        {"id": 1, "page": 7, "text": "TCP is reliable", "score": .8}]

def test_rerank_preserves_metadata(monkeypatch):
    monkeypatch.setattr(reranker, "_model", lambda: SimpleNamespace(predict=lambda pairs: [-1.0, 3.0]))
    result = reranker.rerank("TCP", HITS, limit=1)
    assert result[0]["page"] == 7
    assert result[0]["rerank_score"] == 3.0
    assert "rerank_score" not in HITS[1]

def fake_chat(data):
    return lambda **kwargs: SimpleNamespace(message=SimpleNamespace(content=json.dumps(data)))

def test_valid_sources():
    result = generate_answer("TCP?", HITS, chat=fake_chat({"answer": "Reliable", "sources": [2, 2]}))
    assert result == {"answer": "Reliable", "sources": [{"page": 7, "text": "TCP is reliable"}]}

def test_reject_invalid_sources():
    for ids in ([99], [True], [], "2"):
        result = generate_answer("TCP?", HITS, chat=fake_chat({"answer": "Invented", "sources": ids}))
        assert result == {"answer": NO_ANSWER, "sources": []}

def test_empty_retrieval():
    assert generate_answer("TCP?", []) == {"answer": NO_ANSWER, "sources": []}

def test_pipeline(monkeypatch):
    index = SimpleNamespace(search=lambda question, limit: HITS)
    monkeypatch.setattr(pipeline, "rerank", lambda question, hits, limit: [hits[1]])
    monkeypatch.setattr(pipeline, "generate_answer", lambda question, hits: hits)
    assert pipeline.answer_question(index, "TCP?")[0]["page"] == 7
