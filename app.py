import streamlit as st
import tempfile
from rag_pipeline import build_rag, get_answer
from model_loader import load_model

# Page config
st.set_page_config(
    page_title="AI Document Assistant",
    page_icon="📄",
    layout="centered"
)

st.title("📄 AI Document Assistant")
st.write("Upload a PDF and ask anything about it!")

# Load model once
@st.cache_resource
def get_model():
    return load_model()

llm = get_model()

# Upload PDF
uploaded_file = st.file_uploader("Upload your PDF", type="pdf")

if uploaded_file:
    # Save temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as f:
        f.write(uploaded_file.read())
        pdf_path = f.name

    st.success("✅ PDF uploaded successfully!")

    # Build RAG
    @st.cache_resource
    def get_retriever(path):
        return build_rag(path)

    with st.spinner("🔄 Building knowledge base..."):
        retriever = get_retriever(pdf_path)

    st.success("✅ Knowledge base ready!")

    # Ask question
    question = st.text_input("💬 Ask a question about your document:")

    if question:
        with st.spinner("🤔 Thinking..."):
            answer, sources = get_answer(question, retriever, llm)

        st.subheader("💬 Answer:")
        st.write(answer)

        st.subheader("📚 Retrieved Sources:")
        for i, doc in enumerate(sources):
            with st.expander(f"Chunk {i+1}"):
                st.write(doc.page_content)