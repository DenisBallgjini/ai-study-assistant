import io
import uuid
import pytest
import app as study
from rag import service

@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "UPLOADS", tmp_path)
    monkeypatch.setitem(study.app.config, "TESTING", True)
    return study.app.test_client()

def test_upload_still_generates_study_material(client, monkeypatch):
    pages = [(1, "TCP")]
    monkeypatch.setattr(study, "extract_pages", lambda path: pages)
    monkeypatch.setattr(study, "generate_study_material", lambda p: (
        "Example summary", [{"question": "Card Q", "answer": "Card A"}],
        [{"question": "Quiz Q", "answer": "Quiz A"}]))
    response = client.post("/upload", data={"pdf": (io.BytesIO(b"%PDF-1.4"), "notes.pdf")})
    assert response.status_code == 200
    for text in (b"Example summary", b"Card Q", b"Quiz Q", b"Ask Your Notes"):
        assert text in response.data

def test_ask_requires_document(client):
    assert client.post("/ask", data={"question": "TCP?"}).status_code == 400

def test_ask_modes_and_escaping(client, tmp_path, monkeypatch):
    name = uuid.uuid4().hex + ".pdf"
    (tmp_path / name).write_bytes(b"test")
    with client.session_transaction() as session:
        session["document_id"] = name
    calls = []
    def answer(path, question, mode, extract):
        calls.append((path.name, mode))
        return {"answer": "TCP is reliable", "sources": [{"page": 7, "text": "<script>alert(1)</script>"}]}
    monkeypatch.setattr(service, "answer_document", answer)
    for data in ({"question": "TCP?"}, {"question": "TCP?", "mode": "reranked"}):
        response = client.post("/ask", data=data)
        assert response.status_code == 200
        assert b"PDF page 7" in response.data
        assert b"TCP is reliable" in response.data
        assert b"<script>" not in response.data
    assert calls == [(name, "dense"), (name, "reranked")]
    assert client.post("/ask", data={"question": "TCP?", "mode": "invalid"}).status_code == 400
    assert client.post("/ask", data={"question": " "}).status_code == 400

def test_cache_isolation_and_reuse(tmp_path, monkeypatch):
    service.clear_cache()
    created = []
    class FakeIndex:
        def __init__(self, chunks):
            self.text = chunks[0].text
            self.closed = False
            created.append(self)
        def search(self, question, limit):
            assert not self.closed
            return [{"page": 1, "text": self.text}]
        def close(self):
            self.closed = True
    monkeypatch.setattr(service, "DocumentIndex", FakeIndex)
    monkeypatch.setattr(service, "generate_answer", lambda q, hits: hits)
    paths = [tmp_path / str(i) for i in range(3)]
    for p in paths:
        p.write_text(p.name)
    extract = lambda p: [(1, p.read_text())]
    try:
        for i in (0, 0, 1, 2):
            assert service.answer_document(paths[i], "q", "dense", extract)[0]["text"] == str(i)
        assert len(created) == 3
        assert created[0].closed
    finally:
        service.clear_cache()
