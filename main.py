from src.rag_pipeline import RagPipeline


rag = RagPipeline()
result = rag.invoke(input("Enter your question: "))
print("QUERY:  ", result["query"])
print("ANSWER: ", result["answer"])
print("\nCONTEXT CHUNKS:")
for i, chunk in enumerate(result["context"]):
    print(f"  [{i}] {chunk[:120]}...")