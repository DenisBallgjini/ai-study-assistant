"""Exercise actual multilingual embeddings and Qdrant without Flask."""
from rag.chunking import make_chunks
from rag.vector_store import DocumentIndex

def main():
    chunks = make_chunks([
        (1, "TCP stellt eine zuverlässige, verbindungsorientierte Datenübertragung sicher."),
        (2, "Photosynthese wandelt Lichtenergie in chemische Energie um."),
        (3, "Eine relationale Datenbank speichert Informationen in Tabellen."),
    ])
    index = DocumentIndex(chunks)
    try:
        hits = index.search("Which protocol provides reliable connection-oriented delivery?", limit=3)
        for hit in hits:
            print(f"Page {hit['page']} | score={hit['score']:.4f} | {hit['text']}")
        if hits[0]["page"] != 1:
            raise SystemExit("Unexpected top result; inspect multilingual retrieval.")
        print("Multilingual retrieval smoke test passed.")
    finally:
        index.close()

if __name__ == "__main__":
    main()
