# Portfolio Chatbot API — Local Ollama RAG

**Historical local implementation.** The live portfolio now uses [portfolio-chatbot-cloud](https://github.com/amitr2k11/portfolio-chatbot-cloud), not this laptop-dependent backend.

## Product problem

Answer recruiter questions using retrieved professional knowledge while keeping the generation model local.

## Design

- FastAPI exposes `GET /health` and `POST /chat`.
- `build_index.py` builds a FAISS index from `knowledge.txt` using SentenceTransformer embeddings.
- `rag_search.py` ranks relevant chunks; `main.py` sends selected context to Ollama (`llama3.2:3b` by default).
- The data and binary artifacts are historical snapshots. Rebuild them whenever changing the source.

## Setup

```bash
ollama pull llama3.2:3b
pip install -r requirements.txt
python build_index.py
uvicorn main:app --reload
```

The local endpoint is `http://127.0.0.1:8000`. Example request: `{"question":"What projects are in the portfolio?"}`. Never unpickle files downloaded from an untrusted source; build the index locally from a trusted knowledge file.

## Limitations

Requires a local model and local compute, and is not the portfolio's current Render service. No guarantee of availability, response quality or production security.
