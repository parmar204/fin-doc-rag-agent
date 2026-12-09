from typing import List, Optional, Tuple
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS

from src.config import TOP_K_RETRIEVAL

def retieve_relevant_chunks(
        vectorstore: FAISS,
        query: str,
        top_k: int = TOP_K_RETRIEVAL,
        source_filter: Optional[List[str]] = None,
        use_mmr: bool = True,
) -> List[Document]:
    """
    Retrieves top-k relevant document chunks from FAISS using MMR or similarity search.
    Optionally filters results to specific PDF filenames.
    """

    search_kwargs = {"k": top_k}

    if source_filter:
        # Filter by source_file metadata supports exact match or callable
        search_kwargs["filter"] = lambda metadata: metadata.get("source_file") in source_filter

    if use_mmr:
        search_kwargs["fetch_k"] = max(top_k * 3, 15)
        search_kwargs["lambda_mult"] = 0.7
        retriever = vectorstore.as_retriever(search_type="mmr", search_kwargs=search_kwargs)
    else:
        retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs=search_kwargs)

    return retriever.invoke(query)

def format_context_with_citations(chunks: List[Document]) -> str:
    """
    Formats retrieved chunks into numbered source blocks so Gemini can cite exact files and pages
    """
    if not chunks:
        return "No relevant context found in uploaded documents"

    formatted_blocks=[]
    for idx, doc in enumerate(chunks, start=1):
        source_file = doc.metadata.get("source_file", "Unknown Document")
        page_num = doc.metadata.get("page_number", "?")
        content = doc.page_content.strip()
        block=(
            f"[Source {idx} | File: {source_file} | Page: {page_num}]\n"
            f"{content}"
        )
        formatted_blocks.append(block)

    return "\n\n---\n\n".join(formatted_blocks)

def get_unique_sources(chunks: List[Document]) -> List[Tuple[str, int]]:
    """
    Returns an ordered, deduplicated list of (source_file, page_number) tuples from retrieved chunks.
    """
    seen = set()
    unique_sources: List[Tuple[str, int]] = []

    for doc in chunks:
        key = (
            doc.metadata.get("source_file", "Unknown"),
            int(doc.metadata.get("page_number", 0))
        )
        if key not in seen:
            seen.add(key)
            unique_sources.append(key)

    return unique_sources