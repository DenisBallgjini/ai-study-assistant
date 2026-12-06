"""Exercise real retrieval, reranking and local generation."""
from rag.chunking import make_chunks
from rag.vector_store import DocumentIndex
from rag.pipeline import answer_question
from rag.reranker import rerank

def main():
    chunks = make_chunks([
        (1, "TCP stellt eine zuverlässige, verbindungsorientierte Datenübertragung sicher."),
        (2, "UDP ist verbindungslos und garantiert keine zuverlässige Zustellung."),
        (3, "Photosynthese wandelt Lichtenergie in chemische Energie um."),
    ])
    question = "Which protocol provides reliable connection-oriented delivery?"
    index = DocumentIndex(chunks)
    try:
        ranked = rerank(question, index.search(question), limit=3)
        for hit in ranked:
            print(f"Page {hit['page']} | rerank={hit['rerank_score']:.4f}")
        assert ranked[0]["page"] == 1, "Unexpected top reranked passage"
        result = answer_question(index, question)
        print("Answer:", result["answer"])
        for source in result["sources"]:
            print(f"Source page {source['page']}: {source['text']}")
        assert "tcp" in result["answer"].lower(), "Expected TCP in answer"
        assert any(s["page"] == 1 for s in result["sources"]), "Expected source page 1"
        print("RAG answer smoke test passed.")
    finally:
        index.close()

if __name__ == "__main__":
    main()
