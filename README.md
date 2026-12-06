# RAG Chatbot

I built this to learn how RAG actually works, and to use it for real work. It answers questions in English and Urdu, only from the documents you give it, and it shows the source it used.

I am Faraz Ali Thebo, 7th semester BS AI at SZABIST Hyderabad.

## What it does

You upload a .txt or .pdf, ask a question, and it searches your documents first, then asks a local LLM to answer from what it found. If the answer is not in the documents, it says it does not know instead of guessing.

Try it on the sample docs:
- What is the refund policy?
- How long do I have to return a faulty product?
- SZABIST AI program kitne saal ka hai?
- Dukaan kis waqt khulti hai?

## Screenshot

![Chatbot answering from documents](docs/screenshots/screenshot-main.png)

This is a real run on my PC, with the test file I uploaded. Hostel fee and admission date both came back right, with the source shown.

## How it works

There are only two models here.

1. Embedding model, all-MiniLM-L6-v2. It turns text into numbers so we can search by meaning. It does not write answers.
2. LLM, Qwen3-4B, running locally through Ollama. It writes the answer, but only from the chunks we give it.

The flow is simple:
question -> embed it -> FAISS finds the closest chunks -> build a prompt with those chunks -> LLM answers -> show answer and sources

Files:
- `app.py` is the Streamlit UI
- `rag.py` is the RAG logic, load docs, chunk, embed, search, prompt, call Ollama
- `config.py` has all the settings in one place
- `sample_docs/` has the demo documents

I kept it without LangChain on purpose, so I can see each step and fix it when it breaks.

## How to run it

You need Python and Ollama on your PC.

1. Start Ollama:
```
ollama run huihui_ai/qwen3-abliterated:4b-instruct-2507-q4_K_M
```

2. Install and run:
```
pip install -r requirements.txt
streamlit run app.py
```

Then open the link Streamlit shows, usually http://localhost:8501

I use the 4B model because it is 2.5 GB and fits fully on my RTX 2060 6GB. The 8B and 9B models were too slow on my PC, they kept spilling to CPU.

## Settings I used

Chunk size 800, overlap 150. Top-k 4, temperature 0.2. That worked well for these docs, but it depends on the documents. Smaller chunks help if answers are getting mixed up, bigger top-k helps if the answer is spread across pages.

## What I learned, and what I would fix next

What worked: retrieval is fast with FAISS, and showing sources makes it easy to check if the answer is right.

What I still want to fix: Urdu retrieval could be better with a multilingual embedding model, and right now the index rebuilds every time the app starts. Saving the FAISS index to disk is next. I also want to add a FastAPI backend and a React frontend later, so the same logic can work as a real product.

## Problems I hit

- If Ollama is not running, the app will tell you. Start Ollama first and reload.
- If it says model not found, the download did not finish. Run `ollama pull huihui_ai/qwen3-abliterated:4b-instruct-2507-q4_K_M` first.
- First answer is slow while the model loads. The second one is faster.

## Hire me for one

I build these for businesses too, on Fiverr: https://www.fiverr.com/shadow_pixelone/build-a-custom-ai-chatbot-that-answers-from-your-documents
