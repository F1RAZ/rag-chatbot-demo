"""
RAG core - no magic, every step is visible.

Flow:
  docs (.txt / .pdf in sample_docs/) -> chunk -> embed -> FAISS index
  question -> embed question -> FAISS search (top-k) -> prompt -> Ollama LLM -> answer + sources

Why raw code instead of LangChain here:
  LangChain hides chunking / retrieval / prompting. For learning how RAG
  works, and for debugging it when it breaks for a client, raw is better.
  You can swap in LangChain later - the flow stays the same.

Local model fit (Faraz PC: RTX 2060 6GB):
  Windows takes ~1-1.5GB VRAM, usable is ~4.5GB.
  LLM: huihui_ai/qwen3-abliterated:4b-instruct-2507-q4_K_M, 2.5GB, num_ctx 4096
  -> fits 100% on GPU with headroom. An 8B/9B spills to CPU and gets slow.
  Embeddings: all-MiniLM-L6-v2, 384-dim, tiny, runs on CPU.

All settings live in config.py. This file only does the work.
"""

import os
import requests
import numpy as np
import faiss

from sentence_transformers import SentenceTransformer

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBED_MODEL,
    LLM_TIMEOUT_SECONDS,
    NUM_CTX,
    OLLAMA_MODEL,
    OLLAMA_URL,
    TOP_K,
)

# Kept as module-level names so existing imports keep working.
OLLAMA_URL = OLLAMA_URL
OLLAMA_MODEL = OLLAMA_MODEL
EMBED_MODEL = EMBED_MODEL
CHUNK_SIZE = CHUNK_SIZE
CHUNK_OVERLAP = CHUNK_OVERLAP
TOP_K = TOP_K


def load_documents(folder: str) -> list[dict]:
    """Read .txt and .pdf files. Returns [{'source': name, 'text': ...}]."""
    docs = []
    if not os.path.isdir(folder):
        return docs
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if name.endswith(".txt"):
            with open(path, encoding="utf-8") as f:
                docs.append({"source": name, "text": f.read()})
        elif name.endswith(".pdf"):
            # PyMuPDF, only imported if a PDF is present
            import fitz
            pdf = fitz.open(path)
            text = "\n".join(page.get_text() for page in pdf)
            docs.append({"source": name, "text": text})
    return docs


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split on characters with overlap so a sentence is not cut in half.

    Why 800 / 150: too big = retrieval is noisy, too small = context is lost.
    This is a starting point, tune it per document type.
    """
    chunks, start = [], 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end].strip())
        start = end - overlap
    return [c for c in chunks if c]


class RagStore:
    """Holds chunks + embeddings + FAISS index. Build once, query many times."""

    def __init__(self):
        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.chunks: list[dict] = []  # {'text': ..., 'source': ...}
        self.index = None

    def build(self, docs: list[dict]):
        all_chunks = []
        for doc in docs:
            for piece in chunk_text(doc["text"]):
                all_chunks.append({"text": piece, "source": doc["source"]})
        self.chunks = all_chunks

        # Embed, then L2-normalize so FAISS inner-product = cosine similarity.
        vectors = self.embedder.encode(
            [c["text"] for c in all_chunks], normalize_embeddings=True
        )
        vectors = np.array(vectors, dtype="float32")

        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        return len(all_chunks)

    def search(self, question: str, k: int = TOP_K) -> list[dict]:
        """Embed the question with the SAME model, return top-k chunks."""
        q = self.embedder.encode([question], normalize_embeddings=True)
        q = np.array(q, dtype="float32")
        scores, ids = self.index.search(q, k)
        results = []
        for score, idx in zip(scores[0], ids[0]):
            if idx == -1:
                continue
            chunk = self.chunks[int(idx)]
            results.append({**chunk, "score": float(score)})
        return results


def build_prompt(chunks: list[dict], question: str) -> str:
    context = "\n\n---\n\n".join(
        f"[Source: {c['source']}]\n{c['text']}" for c in chunks
    )
    return f"""You are a helpful assistant. Answer ONLY from the context below.
If the answer is not in the context, say "I don't know from these documents."
Cite the source file name when you use it.

Context:
{context}

Question: {question}

Answer in the same language as the question (English or Urdu):"""


def ask_llm(prompt: str, temperature: float = 0.2) -> str:
    """Call local Ollama. No API key, no cloud cost, data stays on the PC."""
    resp = requests.post(
        OLLAMA_URL,
        json={
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature, "num_ctx": NUM_CTX},
        },
        timeout=LLM_TIMEOUT_SECONDS,
    )
    resp.raise_for_status()
    return resp.json()["response"].strip()


def answer(store: RagStore, question: str, k: int = TOP_K, temperature: float = 0.2):
    chunks = store.search(question, k=k)
    prompt = build_prompt(chunks, question)
    return ask_llm(prompt, temperature=temperature), chunks
