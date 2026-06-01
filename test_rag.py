from rag_pipeline import build_rag, get_answer
from model_loader import load_model

# ✅ Put any PDF file path here
PDF_PATH = r"D:\rag_development\Ritik_Final_cv.pdf" 

# Load model
llm = load_model()

# Build RAG
retriever = build_rag(PDF_PATH)

# Ask a question
question = "What is this document about?"
answer, sources = get_answer(question, retriever, llm)

print("\n💬 Answer:", answer)
print("\n📚 Sources found:", len(sources))
for i, doc in enumerate(sources):
    print(f"\nChunk {i+1}:", doc.page_content[:200])