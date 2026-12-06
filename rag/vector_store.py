"""An isolated in-memory Qdrant index for one document."""
from qdrant_client import QdrantClient, models

from .embeddings import embed_passages, embed_query

class DocumentIndex:
    def __init__(self, chunks):
        self.client = QdrantClient(":memory:")
        self.collection = "document"
        try:
            if not chunks:
                raise ValueError("Document contains no searchable chunks")
            vectors = embed_passages([chunk.text for chunk in chunks])
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=models.VectorParams(
                    size=len(vectors[0]), distance=models.Distance.COSINE
                ),
            )
            self.client.upsert(
                collection_name=self.collection,
                points=[
                    models.PointStruct(id=chunk.id, vector=vector,
                        payload={"page": chunk.page, "text": chunk.text})
                    for chunk, vector in zip(chunks, vectors, strict=True)
                ],
            )
        except Exception:
            self.client.close()
            raise

    def search(self, question, limit=5):
        if not question.strip() or limit < 1:
            raise ValueError("Require a question and positive limit")
        hits = self.client.query_points(
            collection_name=self.collection,
            query=embed_query(question),
            limit=limit,
            with_payload=True,
        ).points
        return [{"id": hit.id, "score": hit.score, **hit.payload} for hit in hits]

    def close(self):
        self.client.close()
