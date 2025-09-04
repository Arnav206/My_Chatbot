import streamlit as st
from PyPDF2 import PdfReader
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.prompts import ChatPromptTemplate
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import HuggingFacePipeline
from transformers import pipeline

st.header("Arnav Note Bot")

with st.sidebar:
    st.title("My Notes")
    file = st.file_uploader("Upload notes PDF and start asking questions", type="pdf")

# Extract text from PDF
if file is not None:
    my_pdf = PdfReader(file)
    text = ""
    for page in my_pdf.pages:
        text += page.extract_text()

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300, chunk_overlap=50, length_function=len
    )
    chunks = splitter.split_text(text)

    # Offline HuggingFace embeddings
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = FAISS.from_texts(chunks, embeddings)

    # User query
    user_query = st.text_input("Enter your query")

    if user_query:
        # Semantic search
        matching_chunks = vector_store.similarity_search(user_query, k=3)

        # Local HuggingFace model for Q&A
        hf_pipeline = pipeline(
            "text2text-generation",
            model="google/flan-t5-small",   # small model for CPU, can change to flan-t5-base/large
            tokenizer="google/flan-t5-small"
        )
        llm = HuggingFacePipeline(pipeline=hf_pipeline)

        # Custom prompt
        customised_prompt = ChatPromptTemplate.from_template(
        """You are my assistant tutor. Answer the question based on the following context.
        If you don't know the answer, say "Sorry ! I don't know....". 

        Context:
        {context}
        Question:
        {input}
        """
        )

        chain = create_stuff_documents_chain(llm, customised_prompt)
        output = chain.invoke({"input": user_query, "context": matching_chunks})
        st.write(output)
