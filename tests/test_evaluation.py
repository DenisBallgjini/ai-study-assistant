import math
import pytest
from evaluation.metrics import metrics
from evaluation.benchmark import lexical
from rag.chunking import make_chunks

def test_perfect_and_missing():
    assert metrics([1, 2], [1, 2], 2) == {"recall": 1.0, "mrr": 1.0, "ndcg": 1.0}
    assert metrics([3], [1, 2]) == {"recall": 0.0, "mrr": 0.0, "ndcg": 0.0}

def test_partial_rank_and_duplicates():
    result = metrics([9, 9, 2, 1], [1, 2], 2)
    assert result["recall"] == .5
    assert result["mrr"] == .5
    assert result["ndcg"] == pytest.approx((1 / math.log2(3)) / (1 + 1 / math.log2(3)))

def test_invalid():
    with pytest.raises(ValueError):
        metrics([], [])
    with pytest.raises(ValueError):
        metrics([1], [1], 0)

def test_lexical():
    chunks = make_chunks([(1, "TCP reliable"), (2, "flowers")])
    assert lexical("What is TCP?", chunks, 5) == [1]
    assert lexical("unrelated", chunks, 5) == []
