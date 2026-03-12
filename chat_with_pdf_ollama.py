import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import streamlit as st
from langchain_community.document_loaders import PDFPlumberLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
import tempfile
import time

# Set Ollama model names
OLLAMA_EMBEDDING_MODEL = "nomic-embed-text"  # Embedding model for Ollama
OLLAMA_LLM_MODEL = "mistral" # "deepseek-r1:14b"  # LLM model for Ollama

llm = OllamaLLM(model=OLLAMA_LLM_MODEL, temperature=0.0)
embeddings = OllamaEmbeddings(model=OLLAMA_EMBEDDING_MODEL)

QA_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template=(
        "You are a financial document QA assistant. Use only the provided context. "
        "If the answer is not present in the context, say you do not have enough information.\n\n"
        "If the question requires calculation, follow these steps:\n"
        "1) Explicitly state the raw numbers found in the context and their source.\n"
        "2) Show the step-by-step mathematical calculation.\n"
        "3) Provide the final answer.\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}\n"
        "Answer:"
    ),
)

st.set_page_config(page_title="Chat with Your PDFs (Ollama)")

st.title("📄💬 Chat with Your PDFs (Ollama)")

# File uploader
uploaded_files = st.file_uploader("Upload PDFs", accept_multiple_files=True, type=["pdf"])

if uploaded_files:
    current_file_names = [f.name for f in uploaded_files]
    
    if "processed_files" not in st.session_state or st.session_state.processed_files != current_file_names:
        documents = []
        with st.spinner("Processing your PDFs... building knowledge base..."):
            # Create a temporary directory to save the uploaded files
            with tempfile.TemporaryDirectory() as temp_dir:
                for file in uploaded_files:
                    # Save the uploaded file to a temporary file
                    temp_file_path = os.path.join(temp_dir, file.name)
                    with open(temp_file_path, "wb") as f:
                        f.write(file.getbuffer())
                    
                    # Load the PDF with better table structure preservation
                    loader = PDFPlumberLoader(temp_file_path)
                    documents.extend(loader.load())

            # Split documents into chunks
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
            docs = text_splitter.split_documents(documents)

            # Inject source filename into chunk content to reduce cross-document confusion
            for chunk in docs:
                source = chunk.metadata.get("source", "")
                filename = os.path.basename(source) if source else "unknown"
                chunk.page_content = f"[Document Source: {filename}]\n{chunk.page_content}"

            # Generate embeddings and store in FAISS
            st.session_state.vector_store = FAISS.from_documents(docs, embeddings)
            
            st.session_state.processed_files = current_file_names

        st.success(f"✅ {len(uploaded_files)} PDFs uploaded and processed! You can now start chatting.")
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # User input
    user_input = st.chat_input("Ask a question about your PDFs...")
    
    if user_input:
        # Immediately add user message to chat history and display it
        st.session_state.messages.append({"role": "user", "content": user_input})
        
        # Display the user message immediately
        with st.chat_message("user"):
            st.markdown(user_input)
        
        # Create QA chain
        retriever = st.session_state.vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 6, "fetch_k": 24, "lambda_mult": 0.7}
        )
        
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=retriever,
            chain_type="stuff",
            return_source_documents=True,
            verbose=True,
            chain_type_kwargs={
                "verbose": True,
                "prompt": QA_PROMPT,
            }
        )
        
        # Get response from the chatbot with spinner
        with st.spinner("Thinking..."):
            response = qa_chain.invoke({"query": user_input})

            # Display retrieved chunks in an expander
            with st.expander("View Retrieved Chunks"):
                for i, doc in enumerate(response["source_documents"]):
                    st.markdown(f"**Chunk {i+1}**")
                    st.markdown(f"**Content:** {doc.page_content}")
                    st.markdown(f"**Source:** {doc.metadata.get('source', 'unknown')} (Page {doc.metadata.get('page', 'unknown')})")
                    st.markdown("---")
            
            response_text = response["result"]
            
        # Display assistant response
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            full_response = ""
            # Simulate streaming with an existing string
            for chunk in response_text.split():
                full_response += chunk + " "
                message_placeholder.markdown(full_response)
                time.sleep(0.05)  # Small delay to simulate streaming
                
        # Store assistant response in session state
        st.session_state.messages.append({"role": "assistant", "content": response_text})
else:
    st.info("Please upload one or multiple PDF files to begin.")
