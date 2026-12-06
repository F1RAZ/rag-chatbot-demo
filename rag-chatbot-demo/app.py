"""
Demo RAG chatbot - Streamlit frontend.
Run:  streamlit run app.py
Needs Ollama running first:  ollama run huihui_ai/qwen3-abliterated:4b-instruct-2507-q4_K_M
"""

import os
import streamlit as st

from rag import RagStore, load_documents, answer

st.set_page_config(page_title="RAG Chatbot Demo", page_icon="💬")
st.title("💬 RAG Chatbot Demo")
st.caption("Answers only from your documents - English + Urdu. Local LLM via Ollama, no cloud.")

# --- Sidebar: the senior controls ---
with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Top-k chunks retrieved", 1, 8, 4)
    temperature = st.slider("Temperature (0 = factual, 1 = creative)", 0.0, 1.0, 0.2)
    st.divider()
    st.markdown("**Model:** Qwen3-4B abliterated (Ollama, local)")
    st.markdown("**Embeddings:** all-MiniLM-L6-v2 (384-dim)")
    st.markdown("**Vector DB:** FAISS (in-memory)")

    uploaded = st.file_uploader("Add your own .txt / .pdf", type=["txt", "pdf"])
    if uploaded is not None:
        os.makedirs("sample_docs", exist_ok=True)
        with open(os.path.join("sample_docs", uploaded.name), "wb") as f:
            f.write(uploaded.getbuffer())
        st.success(f"Saved {uploaded.name} - click Rebuild index below.")
        if st.button("Rebuild index"):
            st.cache_resource.clear()

# --- Build the index once, cache it ---
@st.cache_resource
def get_store():
    store = RagStore()
    docs = load_documents("sample_docs")
    n = store.build(docs)
    return store, n, [d["source"] for d in docs]

try:
    store, n_chunks, sources = get_store()
except Exception as e:
    st.error(f"Could not build index. Is Ollama running? Error: {e}")
    st.stop()

st.info(f"Indexed **{n_chunks} chunks** from: {', '.join(sources)}")

# --- Chat ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("Sources used"):
                for s in msg["sources"]:
                    st.markdown(f"**{s['source']}** (score {s['score']:.3f})")
                    st.text(s["text"][:500])

question = st.chat_input("Ask about the documents...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents, then asking the local LLM..."):
            try:
                reply, chunks = answer(store, question, k=top_k, temperature=temperature)
            except Exception as e:
                reply = (
                    "Could not reach Ollama. Run this in a terminal first:\n\n"
                    "`ollama run huihui_ai/qwen3-abliterated:4b-instruct-2507-q4_K_M`\n\n"
                    f"Error: {e}"
                )
                chunks = []
        st.markdown(reply)
        if chunks:
            with st.expander("Sources used"):
                for s in chunks:
                    st.markdown(f"**{s['source']}** (score {s['score']:.3f})")
                    st.text(s["text"][:500])

    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "sources": chunks}
    )
