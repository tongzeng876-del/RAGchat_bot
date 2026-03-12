import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import re

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_community.vectorstores import FAISS
from langchain.prompts import PromptTemplate
import tempfile
import time
from rag.numeric_guard import is_numeric_query, validate_numeric_evidence




persona = '''
You are a helpful assistant that answers questions based on the provided documents.
Answer the question with detailed information from the documents. If the answer is not in the documents, 
say "I don't have enough information to answer this question." Cite specific parts of the documents when possible.
Consider the chat history for context when answering, but prioritize information from the documents.
'''

template = """
{persona}
        
Chat History:
<history>
{chat_history}
</history>

Given the context information and not prior knowledge, answer the following question:
Question: {user_input}
"""


# make sure you have the following models pulled already with ollama.
# ollama pull mistral
# ollama pull nomic-embed-text

# Set Ollama model names
OLLAMA_EMBEDDING_MODEL = "nomic-embed-text"  # Embedding model for Ollama
OLLAMA_LLM_MODEL = "mistral" # "deepseek-r1:14b"  # LLM model for Ollama


llm = OllamaLLM(model=OLLAMA_LLM_MODEL, temperature=0.5)
embeddings = OllamaEmbeddings(model=OLLAMA_EMBEDDING_MODEL)


ANSWER_PROMPT = PromptTemplate(
    input_variables=["persona", "chat_history", "context", "user_input"],
    template=(
        "{persona}\n\n"
        "Chat History:\n"
        "<history>\n{chat_history}\n</history>\n\n"
        "Context:\n{context}\n\n"
        "Given the context information and not prior knowledge, answer the following question:\n"
        "Question: {user_input}\n"
        "Answer:"
    ),
)


NUMERIC_ANSWER_PROMPT = PromptTemplate(
    input_variables=["persona", "chat_history", "context", "user_input"],
    template=(
        "{persona}\n\n"
        "Chat History:\n"
        "<history>\n{chat_history}\n</history>\n\n"
        "Context:\n{context}\n\n"
        "You are answering a numeric/calculation question.\n"
        "Rules:\n"
        "1) Identify the exact numerator value from context (if needed).\n"
        "2) Identify the exact denominator value from context (if needed).\n"
        "3) Show the formula and calculation steps.\n"
        "4) Do not guess missing numbers.\n"
        "5) Do not infer values not explicitly shown in retrieved context.\n"
        "6) If any required number is missing, say evidence is insufficient.\n\n"
        "Question: {user_input}\n"
        "Answer:"
    ),
)


def build_retrieval_query(user_input, chat_history=None):
    # Keep retrieval query clean: only use the current user question.
    # Do not include full chat history/persona, which can pollute vector search.
    return user_input.strip()


def extract_document_metadata(filename):
    stem = os.path.splitext(filename)[0]
    normalized = re.sub(r"[-\s]+", "_", stem)
    tokens = [t for t in normalized.split("_") if t]
    lowered = stem.lower()

    year_match = re.search(r"\b(19|20)\d{2}\b", stem)
    fiscal_year = year_match.group(0) if year_match else "unknown"

    doc_type = "unknown"
    if "annual" in lowered and "report" in lowered:
        doc_type = "annual_report"
    elif "10-k" in lowered or "10k" in lowered:
        doc_type = "10-k"
    elif "10-q" in lowered or "10q" in lowered:
        doc_type = "10-q"
    elif "earnings" in lowered and "call" in lowered:
        doc_type = "earnings_call"

    stop_tokens = {
        "annual", "report", "10k", "10-k", "10q", "10-q", "earnings", "call", "transcript",
        "fy", "q1", "q2", "q3", "q4",
    }
    company_parts = []
    for t in tokens:
        tl = t.lower()
        if re.fullmatch(r"(19|20)\d{2}", tl) or tl in stop_tokens:
            break
        company_parts.append(t)
    company = " ".join(company_parts).strip() if company_parts else "unknown"

    return {
        "file_name": filename,
        "company": company,
        "fiscal_year": fiscal_year,
        "doc_type": doc_type,
    }


def enrich_chunk_metadata(doc, base_metadata, chunk_index, section_title=None, section_path=None):
    metadata = dict(doc.metadata or {})
    metadata["file_name"] = base_metadata.get("file_name", metadata.get("file_name", "unknown"))
    metadata["company"] = base_metadata.get("company", metadata.get("company", "unknown"))
    metadata["fiscal_year"] = base_metadata.get("fiscal_year", metadata.get("fiscal_year", "unknown"))
    metadata["doc_type"] = base_metadata.get("doc_type", metadata.get("doc_type", "unknown"))

    page = metadata.get("page", None)
    metadata["display_page"] = page + 1 if isinstance(page, int) else metadata.get("display_page", "unknown")
    metadata["section_title"] = section_title if section_title else metadata.get("section_title", "unknown")
    metadata["section_path"] = section_path if section_path else metadata.get("section_path", "unknown")
    metadata["chunk_id"] = (
        f"{metadata.get('file_name', 'unknown')}::p{metadata.get('display_page', 'unknown')}::c{chunk_index}"
    )
    doc.metadata = metadata
    return doc


def infer_section_title(text):
    for line in text.splitlines()[:8]:
        candidate = line.strip()
        if len(candidate) >= 4:
            return candidate[:120]
    return "unknown"


def detect_section_heading(text_line):
    line = (text_line or "").strip()
    if not line:
        return False
    if len(line) < 4 or len(line) > 140:
        return False

    normalized = re.sub(r"\s+", " ", line)
    lower = normalized.lower()

    # SEC-style headings often seen in annual reports.
    if re.match(r"^item\s+\d+[a-z]?([\.:\-\s]|$)", lower):
        return True

    common_headings = [
        "management's discussion and analysis",
        "risk factors",
        "consolidated statements",
        "notes to consolidated financial statements",
        "financial statements",
        "results of operations",
        "liquidity and capital resources",
    ]
    if any(h in lower for h in common_headings):
        return True

    letters_only = re.sub(r"[^A-Za-z]", "", normalized)
    is_mostly_caps = (
        len(letters_only) >= 6
        and letters_only.upper() == letters_only
        and len(normalized.split()) <= 18
    )
    if is_mostly_caps:
        return True

    # Short standalone title-like lines (often section headers in extracted PDF text).
    if (
        len(normalized.split()) <= 12
        and normalized[0].isupper()
        and normalized[-1] not in ".,;"
    ):
        return True

    return False


def split_long_section(section_text, max_chars=1200, overlap=150):
    text = (section_text or "").strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        hard_end = min(start + max_chars, text_len)
        if hard_end == text_len:
            split_end = text_len
        else:
            window = text[start:hard_end]
            min_break = int(max_chars * 0.6)

            split_end = -1
            for pattern in ["\n\n", "\n", ". ", " "]:
                idx = window.rfind(pattern, min_break)
                if idx != -1:
                    split_end = start + idx + len(pattern)
                    break
            if split_end == -1:
                split_end = hard_end

        piece = text[start:split_end].strip()
        if piece:
            chunks.append(piece)

        if split_end >= text_len:
            break
        start = max(split_end - overlap, start + 1)

    if len(chunks) > 1 and len(chunks[-1]) < 180:
        chunks[-2] = f"{chunks[-2]}\n\n{chunks[-1]}".strip()
        chunks.pop()

    return chunks


def split_document_by_sections(pages_or_docs):
    # Structure-aware chunking for financial PDFs:
    # keep headings with their related content, then split only oversized sections.
    if not pages_or_docs:
        return []

    section_docs = []
    current_title = "unknown"
    current_lines = []
    current_start_page = None
    current_end_page = None

    def flush_section(base_metadata):
        nonlocal current_lines, current_start_page, current_end_page, current_title
        section_text = "\n".join(current_lines).strip()
        if not section_text:
            return

        subchunks = split_long_section(section_text, max_chars=1200, overlap=150)
        section_path = (
            f"{base_metadata.get('doc_type', 'unknown')}/"
            f"{base_metadata.get('fiscal_year', 'unknown')}/"
            f"{current_title}"
        )

        display_page = (
            str(current_start_page)
            if current_start_page == current_end_page
            else f"{current_start_page}-{current_end_page}"
        )
        page_value = current_start_page - 1 if isinstance(current_start_page, int) else "unknown"

        for subchunk in subchunks:
            metadata = dict(base_metadata)
            metadata["section_title"] = current_title
            metadata["section_path"] = section_path
            metadata["page_start"] = current_start_page
            metadata["page_end"] = current_end_page
            metadata["display_page"] = display_page
            metadata["page"] = page_value
            section_docs.append(Document(page_content=subchunk, metadata=metadata))

    for doc in pages_or_docs:
        metadata = dict(doc.metadata or {})
        page = metadata.get("page", None)
        display_page = page + 1 if isinstance(page, int) else metadata.get("display_page", "unknown")
        text = doc.page_content or ""
        lines = text.splitlines()

        if current_start_page is None:
            current_start_page = display_page
        current_end_page = display_page

        for raw_line in lines:
            line = raw_line.strip()
            if not line:
                current_lines.append("")
                continue

            if detect_section_heading(line):
                if current_lines:
                    flush_section(metadata)
                    current_lines = []
                current_title = line[:160]
                current_start_page = display_page
                current_end_page = display_page
                current_lines.append(line)
            else:
                current_lines.append(raw_line)
                current_end_page = display_page

    if pages_or_docs:
        flush_section(dict(pages_or_docs[-1].metadata or {}))

    return section_docs


def parse_query_metadata_filters(user_input, known_companies=None):
    query = user_input.lower()
    filters = {}

    year_match = re.search(r"\b(19|20)\d{2}\b", query)
    if year_match:
        filters["fiscal_year"] = year_match.group(0)

    doc_type_patterns = [
        ("annual_report", ["annual report"]),
        ("10-k", ["10-k", "10k"]),
        ("10-q", ["10-q", "10q"]),
        ("earnings_call", ["earnings call"]),
    ]
    for canonical, patterns in doc_type_patterns:
        if any(p in query for p in patterns):
            filters["doc_type"] = canonical
            break

    if known_companies:
        for company in sorted(known_companies, key=len, reverse=True):
            if company == "unknown":
                continue
            if re.search(rf"\b{re.escape(company.lower())}\b", query):
                filters["company"] = company
                break

    return filters


def _matches_filters(doc, metadata_filters):
    if not metadata_filters:
        return True
    metadata = doc.metadata or {}
    for key, expected in metadata_filters.items():
        actual = metadata.get(key, "unknown")
        if str(actual).lower() != str(expected).lower():
            return False
    return True


def retrieve_documents(vector_store, retrieval_query, metadata_filters=None, k=6, fetch_k=28):
    # FAISS retriever in LangChain does not provide strict metadata pre-filtering.
    # Practical tradeoff: over-retrieve semantically, then filter by metadata in Python.
    candidate_docs = vector_store.similarity_search(retrieval_query, k=max(fetch_k, k))
    filtered_docs = [doc for doc in candidate_docs if _matches_filters(doc, metadata_filters)]

    if len(filtered_docs) >= k:
        return filtered_docs[:k]
    if filtered_docs:
        needed = k - len(filtered_docs)
        remainder = [doc for doc in candidate_docs if doc not in filtered_docs]
        return filtered_docs + remainder[:needed]
    return candidate_docs[:k]


def generate_answer(user_input, chat_history, docs, numeric_mode=False):
    context_blocks = []
    for i, doc in enumerate(docs, start=1):
        file_name = doc.metadata.get("file_name", "unknown")
        page = doc.metadata.get("display_page", "unknown")
        context_blocks.append(
            f"[Chunk {i} | Source: {file_name} | Page: {page}]\n{doc.page_content}"
        )

    context = "\n\n".join(context_blocks) if context_blocks else "No relevant context retrieved."
    prompt_template = NUMERIC_ANSWER_PROMPT if numeric_mode else ANSWER_PROMPT
    prompt = prompt_template.format(
        persona=persona,
        chat_history=chat_history if chat_history else "None",
        context=context,
        user_input=user_input,
    )
    return llm.invoke(prompt)





st.set_page_config(page_title="Chat with Your PDFs (Ollama)")

st.title("📄💬 Chat with Your PDFs (Ollama)")

# File uploader
uploaded_files = st.file_uploader("Upload PDFs", accept_multiple_files=True, type=["pdf"])

if uploaded_files:
    documents = []
    known_companies = set()
    upload_signature = tuple(sorted((f.name, f.size) for f in uploaded_files))
    
    # Process PDFs on first upload or when uploaded files change
    if (
        "vector_store" not in st.session_state
        or st.session_state.get("upload_signature") != upload_signature
    ):
        with st.spinner("Processing your PDFs..."):
            # Create a temporary directory to save the uploaded files
            with tempfile.TemporaryDirectory() as temp_dir:
                for file in uploaded_files:
                    # Save the uploaded file to a temporary file
                    temp_file_path = os.path.join(temp_dir, file.name)
                    with open(temp_file_path, "wb") as f:
                        f.write(file.getbuffer())
                    
                    # Load the PDF
                    loader = PyPDFLoader(temp_file_path)
                    loaded_docs = loader.load()
                    base_metadata = extract_document_metadata(file.name)
                    known_companies.add(base_metadata.get("company", "unknown"))
                    for d in loaded_docs:
                        d.metadata.update(base_metadata)
                        page = d.metadata.get("page", None)
                        d.metadata["display_page"] = page + 1 if isinstance(page, int) else "unknown"
                    section_chunks = split_document_by_sections(loaded_docs)
                    documents.extend(section_chunks)

                docs = documents

                # Ensure chunk-level metadata has stable file/page fields
                for idx, chunk in enumerate(docs, start=1):
                    source = chunk.metadata.get("source", "")
                    fallback_name = os.path.basename(source) if source else "unknown"
                    if "file_name" not in chunk.metadata:
                        chunk.metadata["file_name"] = fallback_name
                    section_title = infer_section_title(chunk.page_content)
                    section_path = (
                        f"{chunk.metadata.get('doc_type', 'unknown')}/"
                        f"{chunk.metadata.get('fiscal_year', 'unknown')}/"
                        f"{section_title}"
                    )
                    enrich_chunk_metadata(
                        chunk,
                        chunk.metadata,
                        chunk_index=idx,
                        section_title=section_title,
                        section_path=section_path,
                    )

                # Generate embeddings and store in FAISS
                # ------------------------------------------------- #
                
                # use your embeddings model here
                st.session_state.vector_store = FAISS.from_documents(docs, embeddings)
                st.session_state.known_companies = sorted(c for c in known_companies if c)
                st.session_state.upload_signature = upload_signature
                # ------------------------------------------------- #


        st.success("✅ PDFs uploaded and processed! You can now start chatting.")
    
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
        
        # Get chat history for context
        chat_history = ""
        if len(st.session_state.messages) > 1:  # If there are previous messages
            for i, msg in enumerate(st.session_state.messages[:-1]):  # Exclude the current user message
                role = "User" if msg["role"] == "user" else "Assistant"
                chat_history += f"{role}: {msg['content']}\n\n"
        
        # Get response from the chatbot with spinner
        with st.spinner("Thinking..."):
            # Stage 1: retrieval uses only a clean query from current input
            retrieval_query = build_retrieval_query(user_input, chat_history)
            metadata_filters = parse_query_metadata_filters(
                user_input,
                st.session_state.get("known_companies", []),
            )
            source_documents = retrieve_documents(
                st.session_state.vector_store,
                retrieval_query,
                metadata_filters=metadata_filters,
                k=6,
                fetch_k=28,
            )

            # Guardrail: block numeric answers when retrieved evidence is insufficient.
            numeric_query = is_numeric_query(user_input)
            if numeric_query:
                evidence_check = validate_numeric_evidence(user_input, source_documents)
                if not evidence_check.get("ok", False):
                    response_text = (
                        "Direct Answer:\n"
                        "Insufficient numeric evidence in the retrieved context.\n\n"
                        "Evidence:\n"
                        "The retrieved chunks do not contain enough explicit numbers to compute or verify the answer.\n\n"
                        "Confidence:\n"
                        "Low"
                    )
                else:
                    response_text = generate_answer(
                        user_input,
                        chat_history,
                        source_documents,
                        numeric_mode=True,
                    )
            else:
                # Stage 2: generation uses chat history + retrieved context
                response_text = generate_answer(user_input, chat_history, source_documents)

            # Display retrieved chunks in an expander
            with st.expander("View Retrieved Chunks (Context)"):
                for i, doc in enumerate(source_documents):
                    source_file = doc.metadata.get("file_name", "unknown")
                    source_page = doc.metadata.get("display_page", "unknown")
                    st.markdown(f"**Chunk {i+1}**")
                    st.markdown(f"**Content:** {doc.page_content}")
                    st.markdown(f"**Source:** {source_file} | Page {source_page}")
                    st.markdown("---")
        # Display assistant response
        # with st.chat_message("assistant"):
        #     st.markdown(response_text)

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
    st.info("Please upload PDF files to begin.")
