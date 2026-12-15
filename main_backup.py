
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pathlib import Path
import httpx

app = FastAPI(title="Amit Portfolio AI Assistant")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://amitr2k11.github.io","http://127.0.0.1:5500","http://localhost:5500"],
    allow_methods=["*"],
    allow_headers=["*"],
)

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "llama3.2:3b"

# Load Amit's knowledge base
KNOWLEDGE_FILE = Path(__file__).with_name("knowledge.txt")

def load_knowledge():
    if not KNOWLEDGE_FILE.exists():
        raise RuntimeError("Knowledge file not found")

    return KNOWLEDGE_FILE.read_text(encoding="utf-8")


class ChatRequest(BaseModel):
    question: str


@app.get("/")
def home():
    return {"message": "Amit AI Assistant is running"}


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": MODEL,
        "knowledge_loaded": KNOWLEDGE_FILE.exists()
    }


@app.post("/chat")
async def chat(request: ChatRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(400, "Question cannot be empty")

    if len(question) > 1000:
        raise HTTPException(400, "Question is too long")

    knowledge = load_knowledge()

    prompt = f"""
You are Amit Ranjan's professional AI portfolio assistant.

Use ONLY the supplied knowledge base to answer
questions about Amit.

KNOWLEDGE BASE:
{knowledge}

STRICT RULES:
1. Never invent facts or achievements.
2. Do not confuse your identity with Amit's.
3. If information is unavailable, say:
   "I don't have verified information about that.
   Please contact Amit directly."
4. Answer naturally and professionally.
5. Keep answers concise and relevant.

VISITOR QUESTION:
{question}

ANSWER:
"""

    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.2
        }
    }

    try:
        async with httpx.AsyncClient(timeout=120) as client:
            response = await client.post(
                OLLAMA_URL,
                json=payload
            )

            response.raise_for_status()
            result = response.json()

        return {
            "answer": result["response"].strip()
        }

    except httpx.HTTPError as error:
        raise HTTPException(
            503,
            detail=f"Ollama error: {str(error)}"
        )
