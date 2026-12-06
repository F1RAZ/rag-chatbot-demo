"""
RAG chatbot - Streamlit frontend.
Run:  streamlit run app.py
Needs Ollama running first:
  ollama run huihui_ai/qwen3-abliterated:4b-instruct-2507-q4_K_M

Settings are in config.py. RAG logic is in rag.py.
This file is only the interface.
"""

import os
import time

import requests
import streamlit as st

from config import (
    APP_SUBTITLE,
    APP_TAGLINE,
    APP_TITLE,
    AUTHOR_NAME,
    AUTHOR_ROLE,
    DEFAULT_TEMPERATURE,
    EMBED_MODEL_DISPLAY,
    FIVERR_URL,
    OLLAMA_MODEL,
    OLLAMA_MODEL_DISPLAY,
    OLLAMA_TAGS_URL,
    SAMPLE_QUESTIONS,
    TOP_K,
    TOP_K_MAX,
    TOP_K_MIN,
    VECTOR_DB_DISPLAY,
)
from rag import RagStore, answer, load_documents

st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
  .main { background-color: #0e1117; }
  .brand-title { font-size: 2.4rem; font-weight: 800; margin-bottom: 0; color: #f5f5f5; }
  .brand-sub { font-size: 1.05rem; color: #9aa4b2; margin-top: 0.2rem; }
  .brand-tag { font-size: 0.95rem; color: #cbd5e1; }
  .status-ok { color: #22c55e; font-weight: 700; }
  .status-bad { color: #ef4444; font-weight: 700; }
  .metric-card { background: #1a1f2b; border: 1px solid #2a3345; border-radius: 12px; padding: 14px 16px; }
  .metric-label { font-size: 0.8rem; color: #9aa4b2; text-transform: uppercase; letter-spacing: 0.06em; }
  .metric-value { font-size: 1.4rem; font-weight: 800; color: #f5f5f5; }
  .source-text { background: #1a1f2b; border-radius: 8px; padding: 10px 12px; color: #d1d5db; }
  .footer { text-align: center; color: #6b7280; font-size: 0.85rem; margin-top: 2.5rem; }
  .stButton > button { border-radius: 8px; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def ollama_is_up() -> bool:
    """True if Ollama answers on localhost. Short timeout, never blocks the UI."""
    try:
        resp = requests.get(OLLAMA_TAGS_URL, timeout=2)
        return resp.status_code == 200
    except Exception:
        return False


def chat_to_markdown(messages: list[dict]) -> str:
    lines = [f"# {APP_TITLE} - Chat Export", ""]
    for msg in messages:
        role = "You" if msg["role"] == "user" else "Assistant"
        lines.append(f"## {role}")
        lines.append("")
        lines.append(msg["content"])
        lines.append("")
        if msg.get("sources"):
            lines.append("Sources:")
            for s in msg["sources"]:
                lines.append(f"- {s['source']} (score {s['score']:.3f})")
            lines.append("")
        if msg.get("response_seconds") is not None:
            lines.append(f"Response time: {msg['response_seconds']:.1f}s")
            lines.append("")
    return "\n".join(lines)


def render_sources(chunks: list[dict]):
    """Sources panel with a relevance bar for each chunk."""
    with st.expander(f"Sources used ({len(chunks)})", expanded=False):
        for chunk in chunks:
            score = max(0.0, min(1.0, float(chunk.get("score", 0.0))))
            st.markdown(f"**{chunk['source']}** (relevance {score:.3f})")
            st.progress(score)
            st.markdown(
                f"<div class='source-text'>{chunk['text'][:500]}</div>",
                unsafe_allow_html=True,
            )


# --- Session state ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_question" not in st.session_state:
    st.session_state.pending_question = ""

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
    st.error(f"Could not build the document index. Error: {e}")
    st.info("Check that the sample_docs folder exists and contains .txt or .pdf files.")
    st.stop()

ollama_up = ollama_is_up()

# --- Sidebar ---
with st.sidebar:
    st.markdown("### RAG Chatbot")
    st.caption("Built by Faraz Ali Thebo")

    st.markdown("#### System status")
    if ollama_up:
        st.markdown("<span class='status-ok'>● Ollama online</span>", unsafe_allow_html=True)
    else:
        st.markdown("<span class='status-bad'>● Ollama offline</span>", unsafe_allow_html=True)
        st.warning(
            "Start Ollama first:\n\n"
            f"`ollama run {OLLAMA_MODEL}`\n\n"
            "Leave that window open, then reload this page."
        )
    st.caption(f"Indexed: {n_chunks} chunks from {len(sources)} documents")

    st.divider()
    st.markdown("#### Documents")
    if sources:
        for name in sources:
            st.caption(f"📄 {name}")
    else:
        st.caption("No documents indexed yet.")

    uploaded = st.file_uploader(
        "Add your own .txt / .pdf", type=["txt", "pdf"],
        help="The file is saved into sample_docs/ and indexed after you click Rebuild index.",
    )
    if uploaded is not None:
        os.makedirs("sample_docs", exist_ok=True)
        with open(os.path.join("sample_docs", uploaded.name), "wb") as f:
            f.write(uploaded.getbuffer())
        st.success(f"Saved {uploaded.name}. Click Rebuild index below.")
        if st.button("Rebuild index", use_container_width=True):
            st.cache_resource.clear()
            st.rerun()

    st.divider()
    st.markdown("#### Retrieval")
    top_k = st.slider(
        "Top-k chunks retrieved", TOP_K_MIN, TOP_K_MAX, TOP_K,
        help="How many document chunks FAISS returns for the LLM to read. "
        "1 is fast and precise, 4 is a good balance, 8 gives more context but more noise.",
    )
    temperature = st.slider(
        "Temperature", 0.0, 1.0, DEFAULT_TEMPERATURE,
        help="0.0 is factual and repeatable, 1.0 is creative and random. "
        "Keep it at 0.0-0.3 for answers from documents.",
    )

    st.divider()
    st.markdown("#### Model")
    st.caption(f"**LLM:** {OLLAMA_MODEL_DISPLAY}")
    st.caption(f"**Embeddings:** {EMBED_MODEL_DISPLAY}")
    st.caption(f"**Vector DB:** {VECTOR_DB_DISPLAY}")
    st.caption("**Privacy:** Local only, no cloud, no API key.")

    st.divider()
    col_clear, col_export = st.columns(2)
    with col_clear:
        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
    with col_export:
        st.download_button(
            "Export chat",
            data=chat_to_markdown(st.session_state.messages),
            file_name="rag-chatbot-chat.md",
            mime="text/markdown",
            use_container_width=True,
            disabled=not st.session_state.messages,
        )

# --- Header ---
st.markdown(f"<div class='brand-title'>📄 {APP_TITLE}</div>", unsafe_allow_html=True)
st.markdown(f"<div class='brand-sub'>{APP_SUBTITLE}</div>", unsafe_allow_html=True)
st.markdown(f"<div class='brand-tag'>{APP_TAGLINE}</div>", unsafe_allow_html=True)
st.markdown("")

col_docs, col_chunks, col_model = st.columns(3)
with col_docs:
    st.markdown(
        f"<div class='metric-card'><div class='metric-label'>Documents</div>"
        f"<div class='metric-value'>{len(sources)}</div></div>",
        unsafe_allow_html=True,
    )
with col_chunks:
    st.markdown(
        f"<div class='metric-card'><div class='metric-label'>Indexed chunks</div>"
        f"<div class='metric-value'>{n_chunks}</div></div>",
        unsafe_allow_html=True,
    )
with col_model:
    status = "Online" if ollama_up else "Offline"
    st.markdown(
        f"<div class='metric-card'><div class='metric-label'>Local LLM</div>"
        f"<div class='metric-value'>{status}</div></div>",
        unsafe_allow_html=True,
    )

# --- Sample questions ---
st.markdown("#### Try one")
sample_cols = st.columns(len(SAMPLE_QUESTIONS))
for col, q in zip(sample_cols, SAMPLE_QUESTIONS):
    with col:
        if st.button(q, use_container_width=True):
            st.session_state.pending_question = q

# --- Chat history ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("response_seconds") is not None:
            st.caption(f"⏱ {msg['response_seconds']:.1f}s")
        if msg["role"] == "assistant" and msg.get("sources"):
            render_sources(msg["sources"])


def handle_question(question: str):
    """Append a user question, get an answer, append the reply. Returns nothing."""
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not ollama_up:
            reply = (
                "Ollama is not running, so I cannot generate an answer.\n\n"
                "Start it in a terminal and leave the window open:\n\n"
                f"`ollama run {OLLAMA_MODEL}`\n\n"
                "Then reload this page and ask again."
            )
            st.markdown(reply)
            st.session_state.messages.append(
                {"role": "assistant", "content": reply, "sources": []}
            )
            return

        with st.spinner("Searching your documents, then asking the local LLM..."):
            started = time.time()
            try:
                reply, chunks = answer(
                    store, question, k=top_k, temperature=temperature
                )
                elapsed = time.time() - started
            except Exception as e:
                reply = (
                    "Could not reach Ollama. Run this in a terminal first:\n\n"
                    f"`ollama run {OLLAMA_MODEL}`\n\n"
                    f"Error: {e}"
                )
                chunks = []
                elapsed = time.time() - started
        st.markdown(reply)
        st.caption(f"⏱ {elapsed:.1f}s")
        if chunks:
            render_sources(chunks)

    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "sources": chunks,
         "response_seconds": elapsed}
    )


# --- Input: sample-question button first, then the chat box ---
if st.session_state.pending_question:
    question = st.session_state.pending_question
    st.session_state.pending_question = ""
    handle_question(question)

typed = st.chat_input("Ask about the documents...")
if typed:
    handle_question(typed)

# --- Footer ---
st.markdown(
    f"<div class='footer'>{APP_TITLE}, built by {AUTHOR_NAME} ({AUTHOR_ROLE})<br>"
    f"Local RAG: FAISS + Ollama. No cloud required. "
    f"<a href='{FIVERR_URL}'>Hire on Fiverr</a></div>",
    unsafe_allow_html=True,
)
