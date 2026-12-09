import streamlit as st
from pathlib import Path
from typing import List

from src.config import DATA_RAW_DIR, VECTORESTORE_DIR, TOP_K_RETRIEVAL
from src.vectorestore import get_or_create_vectore
from src.qa_chain import answer_question

# set configuration
st.set_page_config(
    page_title="Multi-Document Financial & Research QA Agent",
    page_icon="📊",
    layout="wide"
)

# Ensure data directories exist
DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
VECTORESTORE_DIR.mkdir(parents=True, exist_ok=True)

def get_indexed_pdfs()->List[Path]:
    """Returns sorted list of files currently stored in data/raw/."""
    return sorted(DATA_RAW_DIR.glob("*.pdf"))

def save_uploaded_files(uploaded_files) -> List[Path]:
    """
    Saves uploaded Streamlit pdf files safely into data/raw/.
    """

    saved_paths: List[Path] = []
    for uploaded_file in uploaded_files:
        safe_name = Path(uploaded_file.name).name
        dest_path = DATA_RAW_DIR / safe_name
        dest_path.write_bytes(uploaded_file.getbuffer())
        saved_paths.append(dest_path)
    return saved_paths

def initialize_session_state():
    """
    Initializes persistent chat history and vectorestore state.
    """

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "vectorstore" not in st.session_state:
        existing_pdfs = get_indexed_pdfs()
        if existing_pdfs:
            try:
                st.session_state.vectorstore = get_or_create_vectore(force_rebuild=False)
            except Exception as e:
                st.session_state.vectorstore = None
                st.error(f"Error loading existing vectore index: {e}")
        else:
            st.session_state.vectorstore = None

initialize_session_state()

# --- SIDEBAR: Dcoument management and retrieval controls ---
with st.sidebar:
    st.header("Document Workspace")
    uploaded_files = st.file_uploader(
        "Upload Financial or Research PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload one or more PDF reports to index locally with FAISS.",
    )

    if st.button("Process & Index PDFs", type="primary", use_container_width=True):
        if not uploaded_files and not get_indexed_pdfs():
            st.warning("Please upload at least one PDF file first.")
        else:
            with st.status("Indexing documents into FAISS...", expanded=True) as status:
                if uploaded_files:
                    saved = save_uploaded_files(uploaded_files)
                    st.write(f"Saved {len(saved)} PDF(s) to workspace.")

                st.write("Chunking pages and generating Sentence-Transformer embeddings...")
                st.session_state.vectorstore = get_or_create_vectore(force_rebuild=True)
                status.update(label="Index ready!", state="complete", expanded=False)
            st.rerun()

    st.divider()

    available_pdfs = [pdf.name for pdf in get_indexed_pdfs()]
    selected_sources = st.multiselect(
        "Filter by Document(s)",
        options=available_pdfs,
        default=available_pdfs,
        help="Restrict answers to specific PDFs or keep all selected for cross-document comparison.",
    )

    top_k = st.slider(
        "Chunks to Retrieve (Top-K)",
        min_value=2,
        max_value=10,
        value=TOP_K_RETRIEVAL,
        help="Higher values pull broader context across documents; lower values keep answers tighter.",
    )

    st.divider()

    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- MAIN AREA: Chat & Citation Viewer ---
st.title("Multi-Document Financial & Research QA Agent")
st.caption(
    "Grounded Q&A with page-level citations powered by LangChain, Sentence-Transformers, FAISS, and Gemini."
)

if st.session_state.vectorstore is None:
    st.info(
        "Upload one or more PDF files in the left sidebar and click **Process & Index PDFs** to start asking questions."
    )
else:
    # Render existing chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

            if msg["role"] == "assistant" and msg.get("sources"):
                st.caption(f"Response time: {msg.get('latency_sec', 0)}s")
                with st.expander("View Referenced Sources & Retrieved Snippets"):
                    st.markdown("**Cited Pages:**")
                    for filename, page in msg["sources"]:
                        st.markdown(f"- `{filename}` — **Page {page}**")

                    if msg.get("snippets"):
                        st.divider()
                        st.markdown("**Retrieved Context Excerpts:**")
                        for idx, snip in enumerate(msg["snippets"], start=1):
                            st.markdown(
                                f"**[{idx}] {snip['source_file']} (Page {snip['page_number']})**"
                            )
                            st.text(snip["text"])

    if user_prompt := st.chat_input(
        "Ask a question across your uploaded documents (e.g., Compare revenue growth across reports)..."
    ):
        if not selected_sources:
            st.warning("Select at least one document in the sidebar filter before asking a question.")
        else:
            # Display & store user message
            st.session_state.messages.append({"role": "user", "content": user_prompt})
            with st.chat_message("user"):
                st.markdown(user_prompt)

            # Generate & display assistant response
            with st.chat_message("assistant"):
                with st.spinner("Retrieving relevant passages and synthesizing answer..."):
                    result = answer_question(
                        vectorstore=st.session_state.vectorstore,
                        question=user_prompt,
                        top_k=top_k,
                        source_filter=selected_sources,
                    )

                st.markdown(result["answer"])
                st.caption(f"Response time: {result['latency_sec']}s")

                snippets_data = [
                    {
                        "source_file": doc.metadata.get("source_file", "Unknown"),
                        "page_number": doc.metadata.get("page_number", "?"),
                        "text": doc.page_content.strip(),
                    }
                    for doc in result["chunks"]
                ]

                if result["sources"]:
                    with st.expander("View Referenced Sources & Retrieved Snippets"):
                        st.markdown("**Cited Pages:**")
                        for filename, page in result["sources"]:
                            st.markdown(f"- `{filename}` — **Page {page}**")

                        st.divider()
                        st.markdown("**Retrieved Context Excerpts:**")
                        for idx, snip in enumerate(snippets_data, start=1):
                            st.markdown(
                                f"**[{idx}] {snip['source_file']} (Page {snip['page_number']})**"
                            )
                            st.text(snip["text"])

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"],
                    "snippets": snippets_data,
                    "latency_sec": result["latency_sec"],
                }
            )