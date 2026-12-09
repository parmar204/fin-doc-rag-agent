import time
from typing import Any, Dict, List, Optional
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS

from src.config import GOOGLE_API_KEY, LLM_MODEL_NAME, LLM_TEMPERATURE, TOP_K_RETRIEVAL
from src.retriever import (
    retieve_relevant_chunks,
    format_context_with_citations,
    get_unique_sources
)

FINANCIAL_QA_SYSTEM_PROMPT = """You are a precise Financial & Research Document Analyst.
Answer the user's question using ONLY the provided context excerpts below.

Strict Rules:
1. Ground every claim, figure, percentage, and comparison directly in the provided context.
2. Cite your sources inline immediately after each claim using the exact format: [File: <filename>, Page <page_number>].
3. If the question compares multiple documents, structure your answer clearly by document or metric so differences stand out.
4. If the provided context does not contain enough information to answer the question, explicitly state: "The provided documents do not contain sufficient information to answer this question." Do NOT guess, extrapolate, or use outside knowledge.
5. Keep numerical units (e.g., millions, crores, %, YoY) exact as written in the source text.

Context Excerpts:
{context}
"""

QA_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", FINANCIAL_QA_SYSTEM_PROMPT),
        ("human", "{question}")
    ]
)

def get_llm(
        model_name: str = LLM_MODEL_NAME,
        temperature: float = LLM_TEMPERATURE,
) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=model_name,
        temperature=temperature,
        google_api_key=GOOGLE_API_KEY,
    )

def answer_question(
        vectorstore: FAISS,
        question: str,
        top_k: int = TOP_K_RETRIEVAL,
        source_filter: Optional[List[str]] = None,
)->Dict[str, Any]:
    """
    Executes the full RAG pipeline for a user question and returns the answer,
    cited sources, retrieved chunks, and execution latency.
    """
    if not question or not question.strip():
        raise ValueError("Question cannot be empty or whitespace.")

    start_time = time.perf_counter()

    # 1. Retrieve relevant chunks from FAISS
    chunks = retieve_relevant_chunks(
        vectorstore=vectorstore,
        query=question,
        top_k=top_k,
        source_filter=source_filter,
    )

    if not chunks:
        return {
            "answer": "No matching passages were found in the indexed documents.",
            "sources": [],
            "chunks": [],
            "latency_sec": round(time.perf_counter() - start_time, 2),
        }

    # 2. Format context and invoke Gemini chain
    formatted_context = format_context_with_citations(chunks)
    llm = get_llm()
    chain = QA_prompt | llm | StrOutputParser()
    answer = chain.invoke(
        {
            "context": formatted_context,
            "question": question,
        }
    )

    latency_sec = round(time.perf_counter() - start_time, 2)

    return {
        "answer":answer,
        "sources": get_unique_sources(chunks),
        "chunks": chunks,
        "latency_sec": latency_sec, 
    }

if __name__ == "__main__":
    from src.vectorestore import get_or_create_vectore

    vs = get_or_create_vectore(force_rebuild=False)
    sample_question = "Summarize the key financial highlights, revenue, or main findings mentioned in the documents."
    result = answer_question(vs, sample_question)

    print("\n=== Question ===")
    print(sample_question)
    print("\n=== Answer ===")
    print(result["answer"])
    print("\n=== Referenced Sources ===")
    for filename, page in result["sources"]:
        print(f"- {filename} (Page {page})")
    print(f"\nLatency: {result['latency_sec']}s")