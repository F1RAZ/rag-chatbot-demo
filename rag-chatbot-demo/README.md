# RAG Chatbot Demo - Answers from Your Documents

A local, private RAG chatbot in English + Urdu. Built by Faraz Ali Thebo, 7th semester BS AI, SZABIST Hyderabad.

No LangChain magic here. Every step is visible in `rag.py`, so you can explain it, debug it, and change it for a client.

## What it does

Ask a question, it searches your documents first, then answers only from what it found, with sources shown.

Try these on the sample docs:
- "What is the refund policy?"
- "How long do I have to return a faulty product?"
- "SZABIST AI program kitne saal ka hai?" (Urdu)
- "Dukaan kis waqt khulti hai?"

Ask something not in the docs, like "What is the weather today?", and it should say it does not know from these documents. That is the point.

## Architecture

```
User question
  -> Streamlit frontend (app.py)
  -> FastAPI-style flow inside rag.py (no server needed for demo)
  -> Embed question (all-MiniLM-L6-v2, 384-dim)
  -> FAISS search, cosine similarity, top-k = 4
  -> Prompt: system instruction + retrieved chunks + question
  -> Local LLM via Ollama (Qwen3-4B abliterated, Q4_K_M)
  -> Answer + sources back to user
```

Ingestion (runs once at startup):
```
.txt / .pdf in sample_docs/
  -> chunk (800 chars, 150 overlap)
  -> embed each chunk
  -> FAISS IndexFlatIP (normalized = cosine similarity)
```

## Stack and why

| Part | Choice | Why this, not the alternative |
|---|---|---|
| LLM | Qwen3-4B abliterated via Ollama, local | 2.5GB, fits 100% on a 6GB RTX 2060. An 8B/9B spills to CPU and gets slow. No API cost, data stays private. Swap for OpenAI GPT-4o-mini if a client wants best quality. |
| Embeddings | all-MiniLM-L6-v2 | Tiny, fast on CPU, good for English + Urdu in this demo. Use a multilingual model for production Urdu. |
| Vector DB | FAISS, in-memory | Free, fast, perfect up to ~100k chunks. Use Chroma for persistence, Pinecone for millions of chunks / many users. |
| Chunking | 800 chars, 150 overlap | Too big = noisy retrieval. Too small = lost context. Tune per doc type. |
| Frontend | Streamlit | Fastest demo. For a real product, use React/Next.js + FastAPI backend. |
| Prompt | Temp 0.2, "answer only from context" | Low temperature = factual. The fallback line stops hallucinations. |

## Run it on your PC (Windows)

1. Start Ollama first, leave the window open:
```
ollama run huihui_ai/qwen3-abliterated:4b-instruct-2507-q4_K_M
```
Check it with `ollama ps` in a second terminal. You want 100% GPU, context 4096.

2. Install and run:
```
pip install -r requirements.txt
streamlit run app.py
```

3. Open the link Streamlit shows, usually http://localhost:8501

Add your own docs: drop a .txt or .pdf into `sample_docs/`, or upload it in the sidebar, then click Rebuild index.

## Files

- `rag.py` - all RAG logic: load, chunk, embed, search, prompt, call Ollama
- `app.py` - Streamlit UI, chat, sources, settings
- `sample_docs/` - 3 demo docs: refund policy, SZABIST AI FAQ, Urdu FAQ
- `requirements.txt` - pinned versions

## What breaks, and how to fix it

- **Wrong answer / wrong chunk:** chunking is usually the problem. Try smaller chunks, add metadata, or use hybrid search (vector + keyword).
- **Hallucination:** lower temperature to 0.1, strengthen the "only from context" instruction, show sources so the user can check.
- **Slow first answer:** the model is loading, or it spilled to CPU. Check `ollama ps`. If CPU share is high, use the 4B model and context 4096, not a bigger model.
- **Urdu answers are weak:** the embedding model is English-biased. Switch to a multilingual embedding model for production.

## Evaluation (do this before you show it to anyone)

Make 20 questions with known answers from the docs. Count:
- correct answers
- answers with the right source cited
- hallucinations (answered when it should have said "I don't know")

Put the numbers here when you have them. That is what makes this look senior, not just "it works".

## Next improvements

- Persist the FAISS index to disk with Chroma instead of rebuilding on startup
- Add a FastAPI backend + React frontend
- Add hybrid search and re-ranking
- Add chat history / memory
- Deploy on Hugging Face Spaces
