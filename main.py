
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import httpx

from rag_search import retrieve_context

app = FastAPI(title="Amit Portfolio AI Assistant")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://amitr2k11.github.io",
        "http://127.0.0.1:5500",
        "http://localhost:5500"
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "llama3.2:3b"


class ChatRequest(BaseModel):
    question: str


@app.get("/")
def home():
    return {"message": "Amit AI Assistant is running with RAG"}


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": MODEL,
        "rag_enabled": True
    }


@app.post("/chat")
async def chat(request: ChatRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(400, "Question cannot be empty")

    if len(question) > 1000:
        raise HTTPException(400, "Question is too long")

    try:
        # Retrieve relevant knowledge using FAISS
        context = retrieve_context(question, top_k=5)

        if not context.strip():
            return {
                "answer": "I don't have verified information about that. Please contact Amit directly."
            }

        prompt = f"""
You are Amit Ranjan's professional AI portfolio assistant.

Answer the visitor using ONLY the retrieved knowledge below.

RETRIEVED KNOWLEDGE:
{context}

STRICT RULES:
1. Use only facts explicitly stated in retrieved knowledge.
2. Every achievement, metric, responsibility and description
   must be supported by the retrieved context.
3. Never add generic claims such as significant improvement,
   successful delivery or better user experience unless
   explicitly supported.
4. Never invent business descriptions or product capabilities.
5. Do not infer causation from an associated metric.
6. If information is insufficient, say:
   "I don't have verified information about that.
   Please contact Amit directly."
7. Keep answers concise, professional and factual.
8. Preserve the original meaning of CV statements.
9. Combine relevant information from multiple retrieved chunks
   when answering a question.
10. For experience questions, cover responsibilities,
    prioritization approach, relevant features and measurable
    outcomes when these are explicitly available.
11. Do not omit relevant details simply because they appear
    in separate retrieved chunks.
12. Do not invent causal relationships between activities
    and outcomes.
13. When answering experience questions, include all
    directly relevant responsibilities found in the context.
14. When a question asks how someone managed or delivered
    something, explain the approach and relevant execution
    responsibilities, not just the job title.
15. Include measurable outcomes only when directly relevant
    and supported by the retrieved context.
16. Do not repeat the same idea using different wording.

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

    except Exception as error:
        raise HTTPException(
            500,
            detail=f"RAG processing error: {str(error)}"
        )
