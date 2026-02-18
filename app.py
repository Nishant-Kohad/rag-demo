import streamlit as st
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# -------------------------------
# Page Configuration
# -------------------------------
st.set_page_config(page_title="C++ RAG Chatbot", page_icon="🚀")
st.title("🚀 C++ RAG Chatbot (Free Version)")
st.write("Ask any question about C++ from the document.")

# -------------------------------
# Load & Create Vector Store
# -------------------------------
@st.cache_resource
def load_vectorstore():
    
    # Load document
    loader = TextLoader("C++_Introduction.txt", encoding="utf-8")
    documents = loader.load()
    
    # Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=30
    )
    docs = text_splitter.split_documents(documents)
    
    # Create HuggingFace embeddings (FREE)
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    
    # Create FAISS vector store
    db = FAISS.from_documents(docs, embeddings)
    
    return db


# Load database once
db = load_vectorstore()

# -------------------------------
# Chat Interface
# -------------------------------
query = st.text_input("Enter your question:")

if query:
    docs = db.similarity_search(query, k=3)

    st.subheader("📚 Retrieved Content:")
    
    combined_context = ""
    for i, doc in enumerate(docs):
        st.markdown(f"**Result {i+1}:**")
        st.write(doc.page_content)
        combined_context += doc.page_content + "\n\n"

    # Simple generated answer (context based)
    st.subheader("🤖 Answer (Based on Retrieved Content):")
    st.write(combined_context)
