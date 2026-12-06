"""Page-aware chunks for retrieval (separate from lecture summaries)."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Chunk:
    id: int
    page: int
    text: str

def make_chunks(pages, size=180, overlap=35):
    """Split each page into overlapping word windows, retaining provenance."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("Require size > overlap >= 0")
    chunks = []
    for page, text in pages:
        words = text.split()
        for start in range(0, len(words), size - overlap):
            end = min(start + size, len(words))
            chunks.append(Chunk(len(chunks), page, " ".join(words[start:end])))
            if end == len(words):
                break
    return chunks
