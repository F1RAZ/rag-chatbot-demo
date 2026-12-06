"""Settings for this RAG chatbot.

Change a value here and the app follows it.
"""

# --- App ---
APP_TITLE = "RAG Chatbot"
APP_SUBTITLE = "Built by Faraz Ali Thebo"
APP_TAGLINE = (
    "Ask questions in English or Urdu. Answers come only from your "
    "documents, with sources shown."
)
AUTHOR_NAME = "Faraz Ali Thebo"
AUTHOR_ROLE = "BS AI student, SZABIST Hyderabad"
FIVERR_URL = (
    "https://www.fiverr.com/shadow_pixelone/"
    "build-a-custom-ai-chatbot-that-answers-from-your-documents"
)

# --- Local LLM (Ollama) ---
# 2.5 GB, fits 100% on an RTX 2060 6GB. Windows takes ~1-1.5 GB VRAM,
# leaving ~4.5 GB usable. An 8B/9B model spills to CPU and gets slow.
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"
OLLAMA_MODEL = "huihui_ai/qwen3-abliterated:4b-instruct-2507-q4_K_M"
OLLAMA_MODEL_DISPLAY = "Qwen3-4B abliterated (Ollama, local)"
NUM_CTX = 4096
LLM_TIMEOUT_SECONDS = 120

# --- Embeddings / retrieval ---
EMBED_MODEL = "all-MiniLM-L6-v2"
EMBED_MODEL_DISPLAY = "all-MiniLM-L6-v2 (384-dim)"
EMBED_DIM = 384
VECTOR_DB_DISPLAY = "FAISS (in-memory, IndexFlatIP)"

# --- Chunking ---
# 800 chars with 150 overlap: big enough to keep context,
# small enough that retrieval stays precise.
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# --- Retrieval / generation defaults ---
TOP_K = 4
TOP_K_MIN = 1
TOP_K_MAX = 8
DEFAULT_TEMPERATURE = 0.2

SAMPLE_QUESTIONS = [
    "What is the refund policy?",
    "How long do I have to return a faulty product?",
    "SZABIST AI program kitne saal ka hai?",
    "Dukaan kis waqt khulti hai?",
]
