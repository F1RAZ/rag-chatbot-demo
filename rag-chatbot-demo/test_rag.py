"""Quick check, no Ollama needed: chunking + FAISS search only.
Run: python test_rag.py
"""
from rag import load_documents, chunk_text, RagStore

docs = load_documents("sample_docs")
print(f"Docs: {[d['source'] for d in docs]}")
print(f"First doc chunks: {len(chunk_text(docs[0]['text']))}")

store = RagStore()
n = store.build(docs)
print(f"Indexed {n} chunks")

for q in ["What is the refund policy?", "Dukaan kis waqt khulti hai?"]:
    hits = store.search(q, k=2)
    print(f"\nQ: {q}")
    for h in hits:
        print(f"  - {h['source']} score={h['score']:.3f}: {h['text'][:120]}...")
