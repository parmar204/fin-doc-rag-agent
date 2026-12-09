from pathlib import Path
from typing import List, Union
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from src.config import EMBEDDING_MODEL_NAME, VECTORESTORE_DIR
from src.ingestion import ingest_documents

def get_embedding_model(model_name: str = EMBEDDING_MODEL_NAME) -> HuggingFaceEmbeddings:
    """
    Initializes the local Sentence-Transformer embedding model with normalized embeddings
    for accurate cosine similarity search in FAISS.
    """
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True,}
    )

def build_and_save_vectorestore(
        chunks: List[Document],
        save_dir: Union[str, Path] = VECTORESTORE_DIR,
) -> FAISS:
    """
    Builds a FAISS vector store from document chunks and saves it locally to disk.
    """

    if not chunks:
        raise ValueError("Cannot build vectore store from and empty list of chunks")

    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    embeddings = get_embedding_model()
    vectorestore = FAISS.from_documents(documents=chunks, embedding=embeddings)
    vectorestore.save_local(str(save_path))

    print(f"FAISS index built with {len(chunks)} vectors and saved to '{save_path}'.")
    return vectorestore

def load_vectorestore(
        save_dir: Union[str, Path] = VECTORESTORE_DIR,
)->FAISS:
    """
    Loads an existing FAISS vector store from local disk.
    """
    save_path = Path(save_dir)
    index_file = save_path / "index.faiss"

    if not index_file.exists():
        raise ValueError(
            f"FAISS index file not found at '{index_file}'. Please ensure the vectore store has been built and saved."
        )
    
    embeddings = get_embedding_model()

    # allow_dangerous_deserialization=True is required by LangChain for local pickle metadata files you created
    return FAISS.load_local(
        folder_path = str(save_path),
        embeddings = embeddings,
        allow_dangerous_deserialization=True,
    )

def get_or_create_vectore(
        force_rebuild: bool = False,
        pdf_paths: Union[List[Union[str, Path]], None] = None,
        save_dir: Union[str, Path] = VECTORESTORE_DIR,
)->FAISS:
    """
    Loads the existing FAISS index if available; otherwise ingests PDFs and builds a new index.
    """
    save_path = Path(save_dir)
    index_file = save_path / "index.faiss"

    if index_file.exists() and not force_rebuild:
        print(f"Loading existing FAISS index from '{index_file}'.")
        return load_vectorestore(save_dir=save_path)

    print(f"FAISS index not found or force_rebuild=True. Ingesting PDFs and building a new index.")
    chunks = ingest_documents(pdf_paths=pdf_paths)
    return build_and_save_vectorestore(chunks=chunks, save_dir=save_path)

if __name__=="__main__":
    # Standalone verification: builds index and runs a quick similarity check
    vs = get_or_create_vectore(force_rebuild=True)
    test_query = "Created for testing"
    results = vs.similarity_search_with_score(test_query, k=3)

    print(f"\nTop 2 similarity matches for: '{test_query}'")
    for i, (doc, score) in enumerate(results, start=1):
        print(f"\n--- Match {i} (L2 Distance Score: {score:.4f}) ---")
        print("Metadata:", doc.metadata)
        print("Snippet:", doc.page_content[:200], "...")