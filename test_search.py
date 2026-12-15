
from rag_search import retrieve_context

question = "How did Amit manage the product backlog at Solera?"

print("\nQUESTION:", question)
print("\nHYBRID RETRIEVED CONTEXT:\n")

context = retrieve_context(question, top_k=5)

print(context)
