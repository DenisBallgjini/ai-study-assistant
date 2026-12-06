import pytest
from rag.chunking import make_chunks
from rag import vector_store

def test_page_provenance_and_overlap():
    chunks = make_chunks([(2, "one two three four five"), (7, "six")], size=3, overlap=1)
    assert [(c.page, c.text) for c in chunks] == [
        (2, "one two three"), (2, "three four five"), (7, "six")
    ]
    assert [c.id for c in chunks] == [0, 1, 2]

def test_empty_and_invalid_chunks():
    assert make_chunks([(1, " ")]) == []
    with pytest.raises(ValueError):
        make_chunks([], size=3, overlap=3)

def test_vector_search_and_isolation(monkeypatch):
    monkeypatch.setattr(vector_store, "embed_passages",
        lambda texts: [[1.0, 0.0] if "TCP" in text else [0.0, 1.0] for text in texts])
    monkeypatch.setattr(vector_store, "embed_query", lambda question: [1.0, 0.0])
    first = vector_store.DocumentIndex(make_chunks([(3, "TCP protocol"), (4, "flowers")]))
    second = vector_store.DocumentIndex(make_chunks([(9, "unrelated document")]))
    try:
        assert first.search("networking", limit=1)[0]["page"] == 3
        assert [hit["page"] for hit in second.search("networking")] == [9]
    finally:
        first.close()
        second.close()
