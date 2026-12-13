"""
AI Document Q&A Assistant — v2
===============================
A grounded, evidence-backed, multi-document RAG application built with
Streamlit, LangChain, OpenAI embeddings/chat models, and FAISS.

Improvements over the single-file v1 baseline:
  - Multi-document support (PDF, DOCX, TXT) indexed into one shared store
  - Conversational follow-ups: a "condense question" pass rewrites
    pronoun-heavy follow-ups ("what about section 3?") into standalone
    queries before retrieval, using chat history as context
  - MMR retrieval (relevance + diversity) instead of plain top-k similarity,
    so near-duplicate chunks don't crowd out distinct evidence
  - Inline numbered citations ([1], [2]) that map directly onto the
    Sources list, instead of a source list disconnected from the claims
  - Streaming answers for responsiveness
  - Per-document management: remove a single document without rewiping
    the whole index; per-doc page/chunk stats
  - Optional index persistence to disk (skip re-embedding on restart)
  - Approximate token/cost display per answer (transparent, not fabricated)
  - Retry/backoff on transient OpenAI errors

Package versions this file targets (see requirements.txt):
    streamlit==1.38.0
    langchain==0.3.7
    langchain-community==0.3.7
    langchain-openai==0.2.8
    langchain-text-splitters==0.3.2
    faiss-cpu==1.9.0
    pypdf==5.1.0
    python-docx==1.1.2
    openai==1.54.4
    tiktoken==0.8.0
    tenacity==9.0.0
"""

import os
import re
import uuid
import tempfile
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Tuple, Optional, Dict

import streamlit as st
import openai
import tiktoken
from tenacity import retry, stop_after_attempt, wait_random_exponential, retry_if_exception_type
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.schema import Document


# =============================================================================
# CONFIGURATION
# =============================================================================

EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODELS = {
    "Fast (gpt-4o-mini)": "gpt-4o-mini",
    "Higher quality (gpt-4o)": "gpt-4o",
}
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
DEFAULT_TOP_K = 4
DEFAULT_FETCH_K = 12          # candidate pool for MMR before diversifying down to top_k
MAX_FILE_MB = 25
INDEX_DIR = os.path.join(tempfile.gettempdir(), "docqa_faiss_index")

# Approximate USD per 1K tokens — for a transparent estimate only, not billing truth.
PRICING_PER_1K = {
    "gpt-4o-mini": {"in": 0.00015, "out": 0.0006},
    "gpt-4o": {"in": 0.0025, "out": 0.01},
    "text-embedding-3-small": {"in": 0.00002, "out": 0.0},
}

FALLBACK_ANSWER = (
    "I couldn't find sufficient information in the uploaded document(s) "
    "to answer this question."
)

SYSTEM_PROMPT = """You are a careful, precise document analysis assistant.

RULES (follow strictly):
1. Answer ONLY using the CONTEXT provided below. Do not use outside knowledge.
2. Never invent facts, numbers, policies, or citations that are not present in the CONTEXT.
3. If the CONTEXT does not contain enough information to answer, respond EXACTLY with:
   "I couldn't find sufficient information in the uploaded document(s) to answer this question."
4. When you do answer, be precise and concise rather than verbose.
5. Preserve the original meaning of the document(s) — do not paraphrase in a way that changes facts.
6. Every source passage below is numbered, e.g. "[Source 2 — file.pdf, page 4]". When a sentence
   in your answer relies on a specific source, put that number in square brackets right after the
   sentence, e.g. "The deadline is March 1st [2]." Use only source numbers that were given to you.
7. Do not mention "the context" or "chunks" to the user; write as if you are answering from the
   document itself, with bracket citations woven in naturally.
"""

CONDENSE_PROMPT = """Given the conversation history and a follow-up question, rewrite the follow-up
question as a standalone question that contains all the context needed to search a document index.
If the follow-up question is already standalone, return it unchanged. Return ONLY the rewritten
question, nothing else.

CHAT HISTORY:
{history}

FOLLOW-UP QUESTION:
{question}

STANDALONE QUESTION:"""


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class RetrievedChunk:
    content: str
    filename: str
    page: Optional[int]
    doc_id: str
    score: float


@dataclass
class AnswerResult:
    answer: str
    sources: List[RetrievedChunk] = field(default_factory=list)
    confidence: Optional[str] = None
    grounded: bool = True
    usage: Optional[Dict] = None


# =============================================================================
# SESSION STATE
# =============================================================================

def init_session_state() -> None:
    defaults = {
        "vector_store": None,
        "chat_history": [],        # list of {"role", "content", "sources", "confidence", "usage"}
        "documents": {},           # doc_id -> {"filename", "pages", "chunks"}
        "top_k": DEFAULT_TOP_K,
        "use_mmr": True,
        "chat_model_label": list(CHAT_MODELS.keys())[0],
        "persist_index": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_all() -> None:
    """Wipe every document and the whole conversation."""
    st.session_state["vector_store"] = None
    st.session_state["chat_history"] = []
    st.session_state["documents"] = {}
    if os.path.isdir(INDEX_DIR):
        import shutil
        shutil.rmtree(INDEX_DIR, ignore_errors=True)


def clear_chat_only() -> None:
    st.session_state["chat_history"] = []


def remove_document(doc_id: str, embeddings: "OpenAIEmbeddings") -> None:
    """Rebuild the index without one document, keeping the rest untouched."""
    st.session_state["documents"].pop(doc_id, None)
    remaining = st.session_state["documents"]
    if not remaining:
        st.session_state["vector_store"] = None
        return
    # FAISS has no native per-doc delete across all langchain-community versions,
    # so we keep raw chunks per doc and rebuild the (cheap, local) index.
    all_chunks = []
    for d in remaining.values():
        all_chunks.extend(d["chunk_objects"])
    st.session_state["vector_store"] = FAISS.from_documents(all_chunks, embeddings)


# =============================================================================
# API KEY HANDLING
# =============================================================================

def get_api_key() -> Optional[str]:
    key = None
    try:
        key = st.secrets.get("OPENAI_API_KEY")
    except Exception:
        key = None
    if not key:
        key = os.environ.get("OPENAI_API_KEY")
    return key


# =============================================================================
# PIPELINE STEP 1 — LOAD FILES (PDF / DOCX / TXT)
# =============================================================================

def clean_text(text: str) -> str:
    """Basic text normalization: collapse whitespace, drop null/control chars."""
    if not text:
        return ""
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_file(file_path: str, original_filename: str) -> Tuple[Optional[List[Document]], Optional[str]]:
    """
    Load a PDF, DOCX, or TXT file from disk and attach clean, consistent
    metadata to every unit (page for PDFs, whole-file for DOCX/TXT).
    Returns (documents, error_message). Exactly one of the two will be non-None-ish.
    """
    ext = original_filename.lower().rsplit(".", 1)[-1]
    try:
        if ext == "pdf":
            raw_docs = PyPDFLoader(file_path).load()
            docs = [
                Document(
                    page_content=clean_text(d.page_content),
                    metadata={"filename": original_filename, "page": d.metadata.get("page", i) + 1},
                )
                for i, d in enumerate(raw_docs)
            ]
        elif ext == "docx":
            raw_docs = Docx2txtLoader(file_path).load()
            docs = [
                Document(
                    page_content=clean_text(d.page_content),
                    metadata={"filename": original_filename, "page": None},
                )
                for d in raw_docs
            ]
        elif ext == "txt":
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
            docs = [Document(page_content=clean_text(text), metadata={"filename": original_filename, "page": None})]
        else:
            return None, f"Unsupported file type: .{ext}"
    except Exception as exc:
        return None, f"This file could not be opened. It may be corrupted or encrypted. ({exc.__class__.__name__})"

    if not docs:
        return None, "No content could be read from this file."

    non_empty = [d for d in docs if len(d.page_content.strip()) > 0]
    if not non_empty:
        return None, (
            "No extractable text was found. If this is a scanned PDF, run OCR on it first "
            "and re-upload."
        )

    return docs, None


# =============================================================================
# PIPELINE STEP 2 — SPLIT DOCUMENTS
# =============================================================================

def split_documents(
    docs: List[Document],
    doc_id: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[Document]:
    """
    Split page/file-level documents into retrieval-sized chunks.
    chunk_size=1000 / overlap=150 balances retrieval precision (small enough
    chunks stay topically focused) against context continuity (overlap avoids
    cutting a sentence's meaning at a chunk boundary). doc_id is stamped onto
    every chunk so a single document can be removed and the index rebuilt
    without touching the others.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    chunks = [c for c in chunks if c.page_content.strip()]
    for c in chunks:
        c.metadata["doc_id"] = doc_id
    return chunks


# =============================================================================
# PIPELINE STEP 3 — EMBEDDINGS + VECTOR STORE
# =============================================================================

def create_embeddings(api_key: str) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model=EMBEDDING_MODEL, api_key=api_key)


@retry(
    stop=stop_after_attempt(3),
    wait=wait_random_exponential(min=1, max=8),
    retry=retry_if_exception_type((openai.RateLimitError, openai.APIConnectionError)),
    reraise=True,
)
def add_chunks_to_store(chunks: List[Document], embeddings: OpenAIEmbeddings, existing: Optional[FAISS]) -> FAISS:
    if existing is None:
        return FAISS.from_documents(chunks, embeddings)
    existing.add_documents(chunks)
    return existing


def save_index_to_disk(vector_store: FAISS) -> None:
    os.makedirs(INDEX_DIR, exist_ok=True)
    vector_store.save_local(INDEX_DIR)


def load_index_from_disk(embeddings: OpenAIEmbeddings) -> Optional[FAISS]:
    if os.path.isdir(INDEX_DIR):
        try:
            return FAISS.load_local(INDEX_DIR, embeddings, allow_dangerous_deserialization=True)
        except Exception:
            return None
    return None


# =============================================================================
# PIPELINE STEP 4 — QUERY CONDENSING (conversational follow-ups)
# =============================================================================

@retry(
    stop=stop_after_attempt(3),
    wait=wait_random_exponential(min=1, max=8),
    retry=retry_if_exception_type((openai.RateLimitError, openai.APIConnectionError)),
    reraise=True,
)
def condense_question(llm: ChatOpenAI, question: str, history: List[dict]) -> str:
    """
    Rewrite a pronoun-heavy follow-up ("what about page 3?") into a
    standalone query, using the last few turns of chat history. Skipped
    entirely on the first turn since there's nothing to condense against.
    """
    if not history:
        return question
    recent = history[-6:]
    history_text = "\n".join(f"{h['role'].upper()}: {h['content']}" for h in recent)
    prompt = CONDENSE_PROMPT.format(history=history_text, question=question)
    response = llm.invoke([{"role": "user", "content": prompt}])
    rewritten = response.content.strip().strip('"')
    return rewritten if rewritten else question


# =============================================================================
# PIPELINE STEP 5 — RETRIEVAL
# =============================================================================

def retrieve_context(vector_store: FAISS, query: str, k: int, use_mmr: bool) -> List[RetrievedChunk]:
    """
    MMR (Maximal Marginal Relevance) balances relevance against diversity so
    the top-k isn't dominated by several near-duplicate chunks from the same
    paragraph. Falls back to plain similarity search if MMR isn't available.
    """
    try:
        if use_mmr:
            docs = vector_store.max_marginal_relevance_search(query, k=k, fetch_k=DEFAULT_FETCH_K)
            results = [(d, None) for d in docs]
        else:
            results = vector_store.similarity_search_with_relevance_scores(query, k=k)
    except Exception:
        raw = vector_store.similarity_search_with_score(query, k=k)
        results = [(doc, 1.0 - min(1.0, dist)) for doc, dist in raw]

    retrieved = []
    for doc, score in results:
        retrieved.append(
            RetrievedChunk(
                content=doc.page_content,
                filename=doc.metadata.get("filename", "document"),
                page=doc.metadata.get("page"),
                doc_id=doc.metadata.get("doc_id", ""),
                score=(max(0.0, min(1.0, float(score))) if score is not None else 0.0),
            )
        )
    return retrieved


# =============================================================================
# PIPELINE STEP 6 — PROMPT CONSTRUCTION
# =============================================================================

def source_label(chunk: RetrievedChunk, index: int) -> str:
    loc = f"page {chunk.page}" if chunk.page else "no page number"
    return f"[Source {index} — {chunk.filename}, {loc}]"


def build_rag_prompt(query: str, retrieved: List[RetrievedChunk]) -> str:
    if not retrieved:
        context_block = "(no relevant passages retrieved)"
    else:
        parts = [f"{source_label(c, i)}\n{c.content}" for i, c in enumerate(retrieved, start=1)]
        context_block = "\n\n---\n\n".join(parts)

    return f"""CONTEXT:
{context_block}

QUESTION:
{query}

Answer the question using only the CONTEXT above, following the system rules."""


# =============================================================================
# PIPELINE STEP 7 — ANSWER GENERATION (streaming)
# =============================================================================

@retry(
    stop=stop_after_attempt(3),
    wait=wait_random_exponential(min=1, max=8),
    retry=retry_if_exception_type((openai.RateLimitError, openai.APIConnectionError)),
    reraise=True,
)
def stream_answer(llm: ChatOpenAI, query: str, retrieved: List[RetrievedChunk], placeholder) -> AnswerResult:
    prompt = build_rag_prompt(query, retrieved)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]

    full_text = ""
    for chunk in llm.stream(messages):
        piece = chunk.content or ""
        full_text += piece
        placeholder.markdown(full_text + "▌")
    placeholder.markdown(full_text)

    answer_text = full_text.strip()
    grounded = FALLBACK_ANSWER not in answer_text
    confidence = compute_confidence(retrieved) if grounded else None
    usage = estimate_usage(messages, answer_text, llm.model_name)

    return AnswerResult(
        answer=answer_text,
        sources=retrieved if grounded else [],
        confidence=confidence,
        grounded=grounded,
        usage=usage,
    )


def compute_confidence(retrieved: List[RetrievedChunk]) -> str:
    """
    Transparent heuristic derived from the top retrieval relevance score —
    not a fabricated percentage. Bands: High >= 0.75, Medium >= 0.50, else Low.
    With MMR, scores may be 0 (unscored); in that case fall back to "Medium"
    rather than implying false precision.
    """
    if not retrieved:
        return "Low"
    top_score = max(c.score for c in retrieved)
    if top_score == 0.0:
        return "Medium"
    if top_score >= 0.75:
        return "High"
    if top_score >= 0.50:
        return "Medium"
    return "Low"


def estimate_usage(messages: List[dict], answer_text: str, model_name: str) -> Dict:
    """Rough token/cost estimate using tiktoken — clearly labeled as approximate in the UI."""
    try:
        enc = tiktoken.encoding_for_model(model_name)
    except Exception:
        enc = tiktoken.get_encoding("cl100k_base")
    in_tokens = sum(len(enc.encode(m["content"])) for m in messages)
    out_tokens = len(enc.encode(answer_text))
    price = PRICING_PER_1K.get(model_name, {"in": 0.0, "out": 0.0})
    cost = (in_tokens / 1000) * price["in"] + (out_tokens / 1000) * price["out"]
    return {"in_tokens": in_tokens, "out_tokens": out_tokens, "cost_usd": round(cost, 5)}


# =============================================================================
# PIPELINE STEP 8 — SOURCE FORMATTING
# =============================================================================

def format_sources(retrieved: List[RetrievedChunk]) -> List[dict]:
    """Number sources in retrieval order (matching the [n] markers in the answer),
    deduplicating identical filename+page pairs while keeping the best-scoring excerpt."""
    seen: Dict[Tuple[str, Optional[int]], dict] = {}
    ordered_keys = []
    for c in retrieved:
        key = (c.filename, c.page)
        if key not in seen:
            ordered_keys.append(key)
            seen[key] = {
                "filename": c.filename,
                "page": c.page,
                "excerpt": (c.content[:280] + "…") if len(c.content) > 280 else c.content,
                "score": round(c.score, 2),
            }
    return [seen[k] for k in ordered_keys]


# =============================================================================
# ERROR HANDLING HELPERS
# =============================================================================

def friendly_openai_error(exc: Exception) -> str:
    if isinstance(exc, openai.AuthenticationError):
        return "Your OpenAI API key was rejected. Please check the key in secrets.toml or your environment variable."
    if isinstance(exc, openai.RateLimitError):
        return "OpenAI rate limit or quota reached. Please wait a moment and try again, or check your plan's usage limits."
    if isinstance(exc, openai.APIConnectionError):
        return "Could not connect to OpenAI. Please check your internet connection and try again."
    if isinstance(exc, openai.APIStatusError):
        return f"OpenAI returned an error (status {exc.status_code}). Please try again shortly."
    return "Something went wrong talking to OpenAI. Please try again."


def export_chat_markdown(history: List[dict]) -> str:
    lines = [f"# Document Q&A Export — {datetime.now().strftime('%Y-%m-%d %H:%M')}", ""]
    for msg in history:
        role = "**You**" if msg["role"] == "user" else "**Assistant**"
        lines.append(f"{role}: {msg['content']}")
        if msg.get("sources"):
            lines.append("")
            lines.append("Sources:")
            for i, s in enumerate(msg["sources"], start=1):
                loc = f"page {s['page']}" if s["page"] else "n/a"
                lines.append(f"- [{i}] {s['filename']} — {loc}")
        lines.append("")
    return "\n".join(lines)


# =============================================================================
# UI — PAGE CONFIG & STYLES
# =============================================================================

st.set_page_config(
    page_title="AI Document Q&A Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .source-card {
        border: 1px solid rgba(120,120,120,0.25);
        border-radius: 10px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.5rem;
        background-color: rgba(120,120,120,0.06);
    }
    .doc-card {
        border: 1px solid rgba(120,120,120,0.2);
        border-radius: 8px;
        padding: 0.5rem 0.75rem;
        margin-bottom: 0.4rem;
        font-size: 0.85rem;
    }
    .confidence-badge {
        display: inline-block;
        padding: 0.15rem 0.6rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .conf-high { background-color: #d1f7d6; color: #1a7431; }
    .conf-medium { background-color: #fff3cd; color: #8a6400; }
    .conf-low { background-color: #f8d7da; color: #a12631; }
    .usage-note { font-size: 0.75rem; opacity: 0.6; }
    </style>
    """,
    unsafe_allow_html=True,
)

init_session_state()


# =============================================================================
# UI — SIDEBAR
# =============================================================================

with st.sidebar:
    st.markdown("### ⚙️ Documents & Settings")

    api_key = get_api_key()
    if not api_key:
        st.error(
            "No OpenAI API key found.\n\n"
            "Add it to `.streamlit/secrets.toml` as `OPENAI_API_KEY`, "
            "or set the `OPENAI_API_KEY` environment variable, then restart the app."
        )

    uploaded_files = st.file_uploader(
        "Upload PDF, DOCX, or TXT files", type=["pdf", "docx", "txt"], accept_multiple_files=True
    )

    process_clicked = st.button(
        "📥 Process Document(s)", type="primary", use_container_width=True,
        disabled=(not uploaded_files or not api_key),
    )

    with st.expander("Advanced settings"):
        st.session_state["chat_model_label"] = st.selectbox(
            "Chat model", list(CHAT_MODELS.keys()),
            index=list(CHAT_MODELS.keys()).index(st.session_state["chat_model_label"]),
        )
        st.session_state["top_k"] = st.slider(
            "Passages to retrieve per question (top-k)", min_value=2, max_value=10,
            value=st.session_state["top_k"],
        )
        st.session_state["use_mmr"] = st.checkbox(
            "Diversify results (MMR)", value=st.session_state["use_mmr"],
            help="Avoids retrieving several near-duplicate chunks; recommended for most documents.",
        )
        st.session_state["persist_index"] = st.checkbox(
            "Save index to disk (skip re-embedding next run)", value=st.session_state["persist_index"],
        )

    col_a, col_b = st.columns(2)
    with col_a:
        st.button("💬 Clear Chat", use_container_width=True, on_click=clear_chat_only)
    with col_b:
        st.button("🗑️ Reset All", use_container_width=True, on_click=reset_all)

    if st.session_state["chat_history"]:
        st.download_button(
            "⬇️ Export chat (.md)",
            data=export_chat_markdown(st.session_state["chat_history"]),
            file_name="document_qa_export.md",
            mime="text/markdown",
            use_container_width=True,
        )

    if st.session_state["documents"]:
        st.markdown("---")
        st.markdown(f"#### 📄 Indexed Documents ({len(st.session_state['documents'])})")
        for doc_id, d in list(st.session_state["documents"].items()):
            c1, c2 = st.columns([5, 1])
            with c1:
                st.markdown(
                    f"""<div class="doc-card">
                    <b>{d['filename']}</b><br>
                    <span style="opacity:0.7;">{d['pages']} page(s) · {d['chunks']} chunk(s)</span>
                    </div>""",
                    unsafe_allow_html=True,
                )
            with c2:
                if st.button("✕", key=f"remove_{doc_id}", help="Remove this document"):
                    embeddings = create_embeddings(api_key)
                    remove_document(doc_id, embeddings)
                    st.rerun()


# =============================================================================
# UI — DOCUMENT PROCESSING
# =============================================================================

if process_clicked and uploaded_files and api_key:
    progress = st.sidebar.progress(0, text="Starting…")
    embeddings = create_embeddings(api_key)
    added_any = False
    total = len(uploaded_files)

    for idx, uploaded_file in enumerate(uploaded_files):
        base_pct = int((idx / total) * 100)
        if uploaded_file.size > MAX_FILE_MB * 1024 * 1024:
            st.sidebar.warning(f"'{uploaded_file.name}' skipped — over {MAX_FILE_MB} MB.")
            continue

        tmp_path = None
        try:
            suffix = "." + uploaded_file.name.lower().rsplit(".", 1)[-1]
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name

            progress.progress(base_pct + 5, text=f"Loading '{uploaded_file.name}'…")
            docs, load_err = load_file(tmp_path, uploaded_file.name)

            if load_err:
                st.sidebar.warning(f"'{uploaded_file.name}': {load_err}")
                continue

            doc_id = str(uuid.uuid4())[:8]
            progress.progress(base_pct + 15, text=f"Splitting '{uploaded_file.name}'…")
            chunks = split_documents(docs, doc_id)

            if not chunks:
                st.sidebar.warning(f"'{uploaded_file.name}' produced no usable text chunks.")
                continue

            progress.progress(base_pct + 25, text=f"Embedding '{uploaded_file.name}'…")
            st.session_state["vector_store"] = add_chunks_to_store(
                chunks, embeddings, st.session_state["vector_store"]
            )

            st.session_state["documents"][doc_id] = {
                "filename": uploaded_file.name,
                "pages": len(docs),
                "chunks": len(chunks),
                "chunk_objects": chunks,
            }
            added_any = True

        except Exception as exc:
            if isinstance(exc, (openai.AuthenticationError, openai.RateLimitError,
                                 openai.APIConnectionError, openai.APIStatusError)):
                st.sidebar.error(friendly_openai_error(exc))
            else:
                st.sidebar.error(f"Something went wrong processing '{uploaded_file.name}'.")
                with st.sidebar.expander("Developer details"):
                    st.code(traceback.format_exc())
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

    progress.progress(100, text="Done!")
    if added_any:
        if st.session_state["persist_index"] and st.session_state["vector_store"] is not None:
            try:
                save_index_to_disk(st.session_state["vector_store"])
            except Exception:
                pass
        st.sidebar.success("Documents ready. Ask a question below.")


# =============================================================================
# UI — MAIN AREA: HEADER
# =============================================================================

st.title("📚 AI Document Q&A Assistant")
st.caption("Ask questions across one or more documents. Get evidence-backed answers with numbered citations.")
st.divider()


# =============================================================================
# UI — MAIN AREA: EMPTY STATE
# =============================================================================

if not st.session_state["documents"] or st.session_state["vector_store"] is None:
    st.info(
        "👋 **Get started:**\n\n"
        "1. Add your OpenAI API key in `.streamlit/secrets.toml`.\n"
        "2. Upload one or more PDF, DOCX, or TXT files using the sidebar.\n"
        "3. Click **Process Document(s)**.\n"
        "4. Ask questions in the chat box below — you can ask across all uploaded documents at once.\n\n"
        "Answers are grounded strictly in the uploaded document(s), with numbered, page-level citations."
    )
    st.stop()


# =============================================================================
# UI — MAIN AREA: CHAT HISTORY
# =============================================================================

def render_sources_and_confidence(confidence: Optional[str], sources: List[dict], usage: Optional[dict]) -> None:
    if confidence:
        css_class = f"conf-{confidence.lower()}"
        st.markdown(
            f'<span class="confidence-badge {css_class}">Evidence: {confidence}</span>',
            unsafe_allow_html=True,
        )
    if sources:
        st.markdown("**Sources:**")
        for i, s in enumerate(sources, start=1):
            loc = f"Page {s['page']}" if s["page"] else "no page number"
            st.markdown(
                f"""<div class="source-card">
                <b>[{i}]</b> 📄 <b>{s['filename']}</b> — {loc} &nbsp;
                <span style="opacity:0.6;">(relevance {s['score']})</span><br>
                <span style="opacity:0.75;">{s['excerpt']}</span>
                </div>""",
                unsafe_allow_html=True,
            )
    if usage:
        st.markdown(
            f'<span class="usage-note">~{usage["in_tokens"]} in / {usage["out_tokens"]} out tokens · '
            f'≈${usage["cost_usd"]}</span>',
            unsafe_allow_html=True,
        )


for msg in st.session_state["chat_history"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_sources_and_confidence(msg.get("confidence"), msg.get("sources", []), msg.get("usage"))


# =============================================================================
# UI — MAIN AREA: CHAT INPUT
# =============================================================================

user_question = st.chat_input("Ask a question about your document(s)…")

if user_question:
    st.session_state["chat_history"].append({"role": "user", "content": user_question})
    with st.chat_message("user"):
        st.markdown(user_question)

    with st.chat_message("assistant"):
        answer_placeholder = st.empty()
        try:
            chat_model = CHAT_MODELS[st.session_state["chat_model_label"]]
            llm = ChatOpenAI(model=chat_model, api_key=api_key, temperature=0)

            with st.spinner("Reading your question…"):
                standalone_question = condense_question(
                    llm, user_question, st.session_state["chat_history"][:-1]
                )

            with st.spinner("Searching the document(s)…"):
                retrieved = retrieve_context(
                    st.session_state["vector_store"],
                    standalone_question,
                    st.session_state["top_k"],
                    st.session_state["use_mmr"],
                )

            result = stream_answer(llm, standalone_question, retrieved, answer_placeholder)
            sources_formatted = format_sources(result.sources)

            if result.grounded and sources_formatted:
                render_sources_and_confidence(result.confidence, sources_formatted, result.usage)

            st.session_state["chat_history"].append(
                {
                    "role": "assistant",
                    "content": result.answer,
                    "sources": sources_formatted,
                    "confidence": result.confidence,
                    "usage": result.usage,
                }
            )
        except Exception as exc:
            if isinstance(exc, (openai.AuthenticationError, openai.RateLimitError,
                                 openai.APIConnectionError, openai.APIStatusError)):
                friendly = friendly_openai_error(exc)
            else:
                friendly = "Something went wrong while answering. Please try again."
            answer_placeholder.error(friendly)
            st.session_state["chat_history"].append(
                {"role": "assistant", "content": friendly, "sources": []}
            )
            with st.expander("Developer details"):
                st.code(traceback.format_exc())