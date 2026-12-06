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
