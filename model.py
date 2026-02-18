import streamlit as st
import os
from dotenv import load_dotenv

#langchain imports
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama 

#step 1: page configuration
st.set_page_config(page_title="RAG with Langchain and HuggingFace", page_icon=":books:")
st.title("RAG with Langchain and HuggingFace")
st.write("Ask any question about C++ programming language and get an answer based on the provided documents.")

#step 2: load environment variables
load_dotenv()

#step 3 : use cache (important for performance)load and preprocess documents
@st.cache_resource
#this is a streamlit decorator that caches the result of the function it decorates. When the function is called with the same arguments, it returns the cached result instead of executing the function again. This can significantly improve performance, especially for expensive operations like loading and preprocessing documents.

#MAIN RAG PIPELINE
def load_vectorstore():
    #load documents
    loader = TextLoader("cpp.txt", encoding="utf-8")
    documents = loader.load()

    #split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
    docs = text_splitter.split_documents(documents)

    #create embeddings
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    #create vectorstore
    db = FAISS.from_documents(docs, embeddings)

    return db

#step 4: load vectordb
db = load_vectorstore()

#extra step load LLM(ollama)
llm = Ollama(model="gemma2:2b", temperature=0.7) # type: ignore

#last step chat interface
query = st.text_input("Enter your question about C++:")

if query:
    with st.spinner("Finding relevant information..."):
        docs = db.similarity_search(query)
        # Combine context, extracting page content from retrieved documents
        #join the retrieved documents into a single string to provide as context to the LLM
        #this becomes the "retrieved context" that the LLM will use to generate an answer
        context = "\n\n".join([doc.page_content for doc in docs])
        
        #prompt engineering
        Prompt = f"Answer the question based on the following retrieved context from C++ documents:\n\n{context}\n\nQuestion: {query}\nAnswer:"
        
        response = llm.invoke(Prompt)
        st.subheader("Answer: 💡")
        st.write(response)

