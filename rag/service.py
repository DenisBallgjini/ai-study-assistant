"""Lazy, bounded, per-document index cache for the local Flask app."""
from collections import OrderedDict
from threading import RLock

from .chunking import make_chunks
from .vector_store import DocumentIndex
from .generator import generate_answer
from .reranker import rerank

_MAX_INDEXES = 2
_indexes = OrderedDict()
_lock = RLock()

def clear_cache():
    with _lock:
        while _indexes:
            _, index = _indexes.popitem()
            index.close()

def answer_document(path, question, mode, extract_pages):
    if mode not in {"dense", "reranked"}:
        raise ValueError("Invalid retrieval mode")
    path = path.resolve()
    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    # Serialize index access, including eviction, to avoid closing an active index.
    with _lock:
        index = _indexes.get(key)
        if index is None:
            index = DocumentIndex(make_chunks(extract_pages(path)))
            _indexes[key] = index
        _indexes.move_to_end(key)
        while len(_indexes) > _MAX_INDEXES:
            _, evicted = _indexes.popitem(last=False)
            evicted.close()
        candidates = index.search(question, limit=12 if mode == "reranked" else 5)
        hits = rerank(question, candidates, limit=5) if mode == "reranked" else candidates
    return generate_answer(question, hits)
