import json
from types import SimpleNamespace
import pytest
from study_material import generate_material, parse_material

def test_focused_generation_and_deduplication():
    calls = []
    def chat(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(message=SimpleNamespace(content=json.dumps({"items": [{"question": "What is TCP?", "answer": "A protocol"}]})))
    result = generate_material([(1, "TCP")], "flashcards", lambda p: ["one", "two"], lambda x: x, "test", chat)
    assert len(result) == 1
    assert len(calls) == 2
    assert "flashcards" in calls[0]["messages"][0]["content"]

def test_invalid_summary():
    with pytest.raises(ValueError):
        parse_material('{"summary": ""}', "summary")

def response(raw):
    return SimpleNamespace(message=SimpleNamespace(content=raw))

def test_retry_incomplete_json():
    replies = iter([response('{"summary":'), response('{"summary":"Recovered notes"}')])
    calls = []
    def chat(**kwargs):
        calls.append(kwargs)
        return next(replies)
    result = generate_material([], "summary", lambda p: ["one"], list, "test", chat, report=True)
    assert "Recovered notes" in result.material
    assert result.failed_sections == []
    assert len(calls) == 2

@pytest.mark.parametrize("kind", ["summary", "flashcards", "quiz"])
def test_partial_results(kind):
    good = '{"summary":"Useful notes"}' if kind == "summary" else '{"items":[{"question":"Q","answer":"A"}]}'
    replies = iter([response(good), response('{}'), response('{}')])
    result = generate_material([], kind, lambda p: ["one", "two"], list, "test", lambda **kw: next(replies), report=True)
    assert result.failed_sections == [2]
    assert ("Useful notes" in result.material and "Generation failed" in result.material) if kind == "summary" else result.material == [{"question":"Q","answer":"A"}]

def test_all_sections_fail():
    with pytest.raises(RuntimeError, match="No sections"):
        generate_material([], "flashcards", lambda p: ["one"], list, "test", lambda **kw: response('{"items":[]}'))

def test_retry_ollama_error():
    import ollama
    calls = []
    def chat(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise ollama.ResponseError("token repeat limit reached", 500)
        return response('{"summary":"Recovered"}')
    assert "Recovered" in generate_material([], "summary", lambda p: ["one"], list, "test", chat)
