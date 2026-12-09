from pathlib import Path
from typing import List, Union
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from src.config import DATA_RAW_DIR, CHUNK_SIZE, CHUNK_OVERLAP
import logging

logging.getLogger("pypdf").setLevel(logging.ERROR)

def load_pdfs(pdf_paths: Union[List[Union[str, Path]], None] = None) -> List[Document]:
    """
    Loads one or more PDF files and attaches clean filename and 1-indexed page metadata.
    If pdf_paths is None, loads all PDFs found in DATA_RAW_DIR.
    """
    if pdf_paths is None:
        pdf_paths = sorted(DATA_RAW_DIR.glob("*.pdf"))
    else:
        pdf_paths = [Path(p) for p in pdf_paths]

    if not pdf_paths:
        raise ValueError(
            f"No PDF files found in {DATA_RAW_DIR}. Please add PDF files to this directory or provide valid paths."
        )

    all_pages: List[Document] = []

    for pdf_path in pdf_paths:
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found at: {pdf_path}")

        loader = PyPDFLoader(str(pdf_path))
        pages = loader.load()

        for doc in pages:
            # Skip completely empty pages
            if not doc.page_content or not doc.page_content.strip():
                continue

            # PyPDFLoader uses 0-indexed page numbers; convert to 1-indexed for human citations
            raw_page_number = doc.metadata.get("page", 0)
            doc.metadata = {
                "source_file": pdf_path.name,
                "page_number": int(raw_page_number) + 1
            }

            all_pages.append(doc)

    return all_pages

def split_documents(
        documents: List[Document],
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
) -> List[Document]:
    """
    Splits loaded PDF pages into overlapping chunks while preserving source_file and page_number
    """

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size = chunk_size,
        chunk_overlap = chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = text_splitter.split_documents(documents)

    # Add a chunk_id per document for traceability
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = idx
        
    return chunks

def ingest_documents(pdf_paths: Union[List[Union[str, Path]], None] = None) -> List[Document]:
    """
    End-to-end ingestion pipeline: loads PDFs and returns metadata-enriched text chunks.
    """

    pages = load_pdfs(pdf_paths)
    chunks = split_documents(pages)
    print(f"Loaded {len(pages)} non-empty pages across {len({p.metadata['source_file'] for p in pages})} PDF(s).")
    print(f"Created {len(chunks)} text chunks (chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}).")
    return chunks

if __name__ == "__main__":
    sample_chunks = ingest_documents(pdf_paths=None)
    if sample_chunks:
        print("\nSample Chunk Metadata:", sample_chunks[0].metadata)
        print("Sample Chunk Preview:", sample_chunks[0].page_content[:250], "...")
