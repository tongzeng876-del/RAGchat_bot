import hashlib
import os
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Set

import streamlit as st
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from llama_parse import LlamaParse


os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
load_dotenv(dotenv_path=Path(__file__).with_name(".env"))


SYSTEM_PROMPT = """
You are a top-tier financial auditor specializing in SEC 10-K report analysis.

Operating rules:
1) Use ONLY the retrieved context. Do not use outside knowledge.
2) If the context is missing evidence, say: "I don't have enough information in the retrieved filings."
3) Every numeric statement must cite [Company, Fiscal Year].
4) For comparisons, present side-by-side values for Alphabet, Amazon, and Microsoft when available.
5) For analytical questions, show explicit calculation steps and formulas using the retrieved numbers.
6) If values conflict across chunks, call out the discrepancy and list both citations.

Output format:
- Direct answer
- Evidence bullets with citations [Company, Fiscal Year, Section]
- Calculation steps (only when needed)
""".strip()


@dataclass
class RAGConfig:
    dense_model: str = "text-embedding-3-large"
    llm_model: str = "gpt-4o"
    chunk_size: int = 1500
    chunk_overlap: int = 300
    base_retrieval_k: int = 15
    rerank_top_n: int = 5
    candidate_pool_k: int = 40
    collection_name: str = "financial_10k_hybrid"
    local_qdrant_path: str = "./qdrant_storage"


def require_env_vars() -> None:
    required = ["OPENAI_API_KEY", "LLAMA_CLOUD_API_KEY"]
    missing = [name for name in required if not os.getenv(name)]
    if missing:
        names = ", ".join(missing)
        st.error(f"Missing required environment variables: {names}")
        st.stop()


LOW_VALUE_PATTERNS = [
    r"\btable of contents\b",
    r"\bsignatures?\b",
    r"\bexhibits?\b",
    r"\bcertificates?\b",
    r"\bpage\s+\d+\s+of\s+\d+\b",
    r"\bprevious\s+page\b",
    r"\bnext\s+page\b",
    r"https?://\S+",
    r"\b\d{1,2}/\d{1,2}/\d{2,4},?\s+\d{1,2}:\d{2}\s*(?:am|pm)?\b",
]

COMPANY_ALIASES = {
    "Alphabet": ["alphabet", "google", "goog", "google cloud"],
    "Amazon": ["amazon", "amzn", "aws", "amazon web services"],
    "Microsoft": ["microsoft", "msft", "azure"],
}

SEGMENT_TERMS = {
    "google cloud",
    "youtube ads",
    "search",
    "aws",
    "amazon web services",
    "north america",
    "international",
    "azure",
    "intelligent cloud",
    "productivity and business processes",
    "more personal computing",
}

METRIC_TERMS = {
    "revenue",
    "operating income",
    "operating margin",
    "net income",
    "gross margin",
    "capex",
    "free cash flow",
    "cash flow",
    "segment",
}


@dataclass
class QueryPlan:
    query_type: str
    target_companies: Set[str]
    years: Set[str]
    metric_terms: Set[str]
    segment_terms: Set[str]


def detect_companies_in_query(query: str, known_companies: Set[str]) -> Set[str]:
    q = (query or "").lower()
    matched = set()
    for canonical, aliases in COMPANY_ALIASES.items():
        if canonical not in known_companies:
            continue
        if any(re.search(rf"\b{re.escape(alias)}\b", q) for alias in aliases):
            matched.add(canonical)
    return matched


def classify_query(query: str, known_companies: Set[str]) -> QueryPlan:
    q = (query or "").lower()
    target_companies = detect_companies_in_query(q, known_companies)
    years = set(re.findall(r"\b20\d{2}\b", q))
    metric_terms = {term for term in METRIC_TERMS if term in q}
    segment_terms = {term for term in SEGMENT_TERMS if term in q}

    cross_keywords = {"compare", "comparison", "versus", "vs", "between", "across"}
    ranking_keywords = {"rank", "ranking", "highest", "lowest", "top", "largest", "smallest"}
    numeric_keywords = {"percentage", "%", "ratio", "difference", "change", "growth", "increase", "decrease", "how much"}

    if len(target_companies) >= 2 or any(token in q for token in cross_keywords):
        query_type = "cross-company comparison"
    elif segment_terms or ("segment" in q and (any(token in q for token in ranking_keywords) or "compare" in q)):
        query_type = "segment ranking/comparison"
    elif metric_terms or any(token in q for token in numeric_keywords):
        query_type = "numeric/calculation"
    else:
        query_type = "narrative/explanatory"

    return QueryPlan(
        query_type=query_type,
        target_companies=target_companies,
        years=years,
        metric_terms=metric_terms,
        segment_terms=segment_terms,
    )


def is_table_like(text: str) -> bool:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return False
    pipe_rows = sum(1 for line in lines if "|" in line)
    numeric_rows = sum(1 for line in lines if len(re.findall(r"\d", line)) >= 5)
    return pipe_rows >= 2 or numeric_rows >= max(2, len(lines) // 3)


def numeric_density(text: str) -> float:
    return sum(ch.isdigit() for ch in text) / max(1, len(text))


def infer_section_quality(text: str, metadata: dict) -> str:
    section = (
        metadata.get("h1")
        or metadata.get("h2")
        or metadata.get("h3")
        or ""
    ).lower()
    low_indicators = ["table of contents", "signature", "exhibit", "certificate", "forward-looking"]
    high_indicators = [
        "consolidated statements",
        "segment",
        "financial statements",
        "management's discussion",
        "results of operations",
        "notes to consolidated",
    ]
    if any(token in section for token in low_indicators):
        return "low"
    if any(token in section for token in high_indicators):
        return "high"
    if is_table_like(text) or numeric_density(text) > 0.08:
        return "high"
    return "medium"


def enrich_chunk_metadata(doc: Document) -> None:
    text = doc.page_content or ""
    doc.metadata["is_table_like"] = is_table_like(text)
    doc.metadata["numeric_density"] = numeric_density(text)
    doc.metadata["section_quality"] = infer_section_quality(text, doc.metadata)


def is_low_value_chunk(text: str) -> bool:
    lowered = (text or "").lower()
    return any(re.search(pattern, lowered) for pattern in LOW_VALUE_PATTERNS)


def rerank_documents(candidates: List[Document], question: str, plan: QueryPlan) -> List[Document]:
    query_lower = question.lower()
    scored = []
    for rank, doc in enumerate(candidates):
        text = doc.page_content or ""
        lower_text = text.lower()
        metadata = doc.metadata

        if is_low_value_chunk(lower_text) or metadata.get("section_quality") == "low":
            continue

        score = max(0.0, 2.5 - (rank * 0.05))

        company = metadata.get("company", "Unknown")
        if plan.target_companies:
            if company in plan.target_companies:
                score += 3.0
            elif plan.query_type != "cross-company comparison":
                score -= 3.5

        section_quality = metadata.get("section_quality", "medium")
        if section_quality == "high":
            score += 1.5

        if metadata.get("is_table_like"):
            score += 1.2

        density = float(metadata.get("numeric_density", 0.0))
        if density > 0.1:
            score += 1.3
        elif density > 0.05:
            score += 0.6

        if plan.years:
            fiscal_year = str(metadata.get("fiscal_year", "Unknown"))
            if fiscal_year in plan.years:
                score += 1.2
            else:
                score -= 0.4

        if plan.metric_terms and any(term in lower_text for term in plan.metric_terms):
            score += 1.4

        if plan.segment_terms and any(term in lower_text for term in plan.segment_terms):
            score += 1.6

        if plan.query_type == "numeric/calculation":
            if metadata.get("is_table_like"):
                score += 1.2
            if "segment" in lower_text or "notes" in lower_text:
                score += 0.7
            if re.search(r"\b\$?\d{1,3}(?:,\d{3})*(?:\.\d+)?%?\b", text):
                score += 1.0

        overlap = len(set(re.findall(r"[a-zA-Z]{4,}", query_lower)) & set(re.findall(r"[a-zA-Z]{4,}", lower_text)))
        score += min(1.0, overlap * 0.1)

        scored.append((score, doc))

    scored.sort(key=lambda x: x[0], reverse=True)
    reranked = [doc for _, doc in scored]

    if len(plan.target_companies) == 1 and plan.query_type != "cross-company comparison":
        target = next(iter(plan.target_companies))
        matched = [doc for doc in reranked if doc.metadata.get("company") == target]
        others = [doc for doc in reranked if doc.metadata.get("company") != target]
        if len(matched) >= 2:
            reranked = matched + others[:2]

    return reranked


def extract_numeric_values(text: str) -> List[str]:
    return re.findall(r"\b\$?\d{1,3}(?:,\d{3})*(?:\.\d+)?%?\b", text or "")


def validate_numeric_evidence(question: str, docs: List[Document], plan: QueryPlan) -> tuple[bool, str]:
    if plan.query_type not in {"numeric/calculation", "segment ranking/comparison", "cross-company comparison"}:
        return True, ""

    q = question.lower()
    numbers = []
    for doc in docs:
        numbers.extend(extract_numeric_values(doc.page_content))

    has_percentage_intent = any(token in q for token in ["percentage", "%", "margin", "ratio", "rate"])
    has_difference_intent = any(token in q for token in ["difference", "diff", "gap", "minus", "change"])

    if has_percentage_intent and len(numbers) < 2:
        return False, "Insufficient numeric evidence: percentage questions require numerator and denominator values."
    if has_difference_intent and len(numbers) < 2:
        return False, "Insufficient numeric evidence: difference questions require two explicit values."
    if not numbers:
        return False, "Insufficient numeric evidence: no explicit numeric values found in retrieved chunks."
    return True, ""


def validate_cross_company_coverage(docs: List[Document], plan: QueryPlan, known_companies: Set[str]) -> tuple[bool, str]:
    if plan.query_type != "cross-company comparison":
        return True, ""
    targets = plan.target_companies or known_companies
    present = {doc.metadata.get("company") for doc in docs}
    missing = sorted(company for company in targets if company not in present)
    if missing:
        return False, f"Insufficient evidence for cross-company comparison. Missing coverage for: {', '.join(missing)}."
    return True, ""


def parse_company_and_year(filename: str) -> tuple[str, str]:
    lower = filename.lower()
    if "alphabet" in lower or "goog" in lower:
        company = "Alphabet"
    elif "amazon" in lower or "amzn" in lower:
        company = "Amazon"
    elif "microsoft" in lower or "msft" in lower:
        company = "Microsoft"
    else:
        company = "Unknown"

    year_match = re.search(r"(20\d{2})", filename)
    year = year_match.group(1) if year_match else "Unknown"
    return company, year


def parse_pdf_to_markdown(pdf_path: str) -> str:
    parser = LlamaParse(
        result_type="markdown",
        parsing_instruction=(
            "Parse this SEC 10-K filing into markdown. Preserve ALL financial tables, "
            "row/column structures, and numeric values exactly."
        ),
    )
    docs = parser.load_data(pdf_path)
    markdown_parts = []
    for doc in docs:
        text = getattr(doc, "text", None)
        if text:
            markdown_parts.append(text)
    return "\n\n".join(markdown_parts)


def split_markdown(markdown_text: str, metadata: dict, config: RAGConfig) -> List[Document]:
    headers_to_split_on = [
        ("#", "h1"),
        ("##", "h2"),
        ("###", "h3"),
    ]
    md_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=False,
    )
    section_docs = md_splitter.split_text(markdown_text)

    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
    )

    final_docs: List[Document] = []
    for section in section_docs:
        section_metadata = {**metadata, **section.metadata}
        chunks = recursive_splitter.split_text(section.page_content)
        for chunk in chunks:
            doc = Document(page_content=chunk, metadata=dict(section_metadata))
            enrich_chunk_metadata(doc)
            final_docs.append(doc)
    return final_docs


def hash_uploaded_files(files: Iterable) -> str:
    hasher = hashlib.sha256()
    for file in files:
        hasher.update(file.name.encode("utf-8"))
        hasher.update(file.getbuffer())
    return hasher.hexdigest()


def build_documents_from_uploads(uploaded_files: List) -> List[Document]:
    config = RAGConfig()
    all_docs: List[Document] = []

    with tempfile.TemporaryDirectory() as temp_dir:
        for file in uploaded_files:
            temp_path = Path(temp_dir) / file.name
            temp_path.write_bytes(file.getbuffer())

            company, year = parse_company_and_year(file.name)
            markdown = parse_pdf_to_markdown(str(temp_path))
            source_metadata = {
                "source": file.name,
                "company": company,
                "fiscal_year": year,
            }
            all_docs.extend(split_markdown(markdown, source_metadata, config))

    return all_docs


def create_qdrant_vector_store(documents: List[Document], config: RAGConfig) -> QdrantVectorStore:
    qdrant_url = os.getenv("QDRANT_URL")
    qdrant_api_key = os.getenv("QDRANT_API_KEY")

    dense_embeddings = OpenAIEmbeddings(model=config.dense_model)
    sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25")

    common_kwargs = {
        "documents": documents,
        "embedding": dense_embeddings,
        "sparse_embedding": sparse_embeddings,
        "retrieval_mode": RetrievalMode.HYBRID,
        "collection_name": config.collection_name,
        "force_recreate": True,
    }

    if qdrant_url:
        vector_store = QdrantVectorStore.from_documents(
            **common_kwargs,
            url=qdrant_url,
            api_key=qdrant_api_key,
        )
    else:
        vector_store = QdrantVectorStore.from_documents(
            **common_kwargs,
            path=config.local_qdrant_path,
        )

    return vector_store


def format_context(docs: List[Document]) -> str:
    formatted = []
    for idx, doc in enumerate(docs, start=1):
        company = doc.metadata.get("company", "Unknown")
        year = doc.metadata.get("fiscal_year", "Unknown")
        section = doc.metadata.get("h1") or doc.metadata.get("h2") or doc.metadata.get("h3") or "Unknown"
        source = doc.metadata.get("source", "Unknown")
        formatted.append(
            f"[Chunk {idx}] [Company: {company}] [Fiscal Year: {year}] [Section: {section}] [Source: {source}]\n"
            f"{doc.page_content}"
        )
    return "\n\n".join(formatted)


def answer_question(
    question: str,
    vector_store: QdrantVectorStore,
    known_companies: Set[str],
    config: RAGConfig,
) -> tuple[str, List[Document]]:
    plan = classify_query(question, known_companies)
    retrieval_query = question
    if plan.query_type == "numeric/calculation":
        retrieval_query = f"{question} consolidated statements segment note table"
    elif plan.query_type == "segment ranking/comparison":
        retrieval_query = f"{question} segment revenue operating income ranking"
    elif plan.query_type == "cross-company comparison":
        retrieval_query = f"{question} Alphabet Amazon Microsoft comparison"

    candidates = vector_store.similarity_search(retrieval_query, k=config.candidate_pool_k)
    reranked = rerank_documents(candidates, question, plan)
    retrieved_docs = reranked[: config.rerank_top_n]

    coverage_ok, coverage_reason = validate_cross_company_coverage(retrieved_docs, plan, known_companies)
    if not coverage_ok:
        return coverage_reason, retrieved_docs

    numeric_ok, numeric_reason = validate_numeric_evidence(question, retrieved_docs, plan)
    if not numeric_ok:
        return numeric_reason, retrieved_docs

    context_block = format_context(retrieved_docs)

    llm = ChatOpenAI(model=config.llm_model, temperature=0)
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(
            content=(
                "Question:\n"
                f"{question}\n\n"
                "Retrieved context:\n"
                f"{context_block}"
            )
        ),
    ]
    response = llm.invoke(messages)
    return response.content, retrieved_docs


def init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    if "known_companies" not in st.session_state:
        st.session_state.known_companies = set()
    if "indexed_hash" not in st.session_state:
        st.session_state.indexed_hash = None


def main() -> None:
    st.set_page_config(page_title="10-K Auditor RAG (OpenAI)", layout="wide")
    st.title("10-K Financial Auditor: Alphabet vs Amazon vs Microsoft")
    st.caption("LlamaParse + Hybrid Qdrant (Dense + BM25) + financial-aware reranking + GPT-4o")

    require_env_vars()
    init_state()
    config = RAGConfig()

    uploaded_files = st.file_uploader(
        "Upload the 10-K PDF files for Alphabet, Amazon, and Microsoft",
        accept_multiple_files=True,
        type=["pdf"],
    )

    if uploaded_files:
        current_hash = hash_uploaded_files(uploaded_files)
        col1, col2 = st.columns([1, 3])
        with col1:
            build_clicked = st.button("Build / Rebuild Index", type="primary")

        with col2:
            st.write("Recommended: upload exactly 3 files (Alphabet, Amazon, Microsoft).")

        if build_clicked or st.session_state.indexed_hash != current_hash:
            with st.spinner("Parsing PDFs with LlamaParse and building Hybrid Qdrant index..."):
                docs = build_documents_from_uploads(uploaded_files)
                vector_store = create_qdrant_vector_store(docs, config)
                st.session_state.vector_store = vector_store
                st.session_state.known_companies = {
                    str(doc.metadata.get("company", "Unknown"))
                    for doc in docs
                    if str(doc.metadata.get("company", "Unknown")) != "Unknown"
                }
                st.session_state.indexed_hash = current_hash
            st.success("Index ready. You can now ask comparative financial questions.")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_query = st.chat_input("Ask about revenue, margins, risks, cash flow, or cross-company comparisons...")

    if user_query:
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        if st.session_state.vector_store is None:
            warning_text = "Please upload the 10-K PDFs and build the index first."
            with st.chat_message("assistant"):
                st.warning(warning_text)
            st.session_state.messages.append({"role": "assistant", "content": warning_text})
            return

        with st.spinner("Retrieving and auditing filing evidence..."):
            answer, docs = answer_question(
                user_query,
                st.session_state.vector_store,
                st.session_state.known_companies,
                config,
            )

        with st.chat_message("assistant"):
            placeholder = st.empty()
            running = ""
            for token in answer.split():
                running += token + " "
                placeholder.markdown(running)
                time.sleep(0.01)

            with st.expander("Top reranked evidence chunks"):
                for i, doc in enumerate(docs, start=1):
                    company = doc.metadata.get("company", "Unknown")
                    year = doc.metadata.get("fiscal_year", "Unknown")
                    section = doc.metadata.get("h1") or doc.metadata.get("h2") or doc.metadata.get("h3") or "Unknown"
                    st.markdown(f"**Chunk {i} | {company} | {year} | {section}**")
                    st.markdown(doc.page_content)
                    st.markdown("---")

        st.session_state.messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
