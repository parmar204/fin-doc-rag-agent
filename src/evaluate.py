import json
import re
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.config import BASE_DIR, TOP_K_RETRIEVAL
from src.vectorestore import get_or_create_vectore
from src.retriever import retieve_relevant_chunks
from src.qa_chain import answer_question


@dataclass
class EvalTestCase:
    question: str
    expected_file: Optional[str] = None      # None if question is intentionally unanswerable
    expected_page: Optional[int] = None      # Expected 1-indexed page number
    is_answerable: bool = True               # False for negative/hallucination-guard test cases


def check_citation_present(answer_text: str) -> bool:
    """Checks whether Gemini included at least one inline [File: ..., Page ...] citation."""
    pattern = r"\[File:\s*[^,\]]+,\s*Page\s*\d+\]"
    return bool(re.search(pattern, answer_text))


def check_refusal_present(answer_text: str) -> bool:
    """Checks whether Gemini properly declined an out-of-scope question."""
    refusal_phrases = [
        "do not contain sufficient information",
        "not mentioned in the provided",
        "no information provided",
        "cannot be answered from the provided",
    ]
    lower_ans = answer_text.lower()
    return any(phrase in lower_ans for phrase in refusal_phrases)


def evaluate_rag_pipeline(
    test_cases: List[EvalTestCase],
    top_k: int = TOP_K_RETRIEVAL,
    use_mmr: bool = True,
    save_report_path: Optional[Path] = None,
) -> Dict:
    """
    Runs retrieval and end-to-end generation evaluation on a benchmark set of test cases.
    Returns summary metrics (Hit Rate@K, MRR@K, Citation Rate, Abstention Accuracy, Latency).
    """
    vectorstore = get_or_create_vectore(force_rebuild=False)

    answerable_cases = [tc for tc in test_cases if tc.is_answerable]
    unanswerable_cases = [tc for tc in test_cases if not tc.is_answerable]

    hits = 0
    reciprocal_ranks: List[float] = []
    citations_valid = 0
    refusals_valid = 0
    retrieval_latencies: List[float] = []
    total_latencies: List[float] = []
    detailed_results = []

    print(f"\nRunning RAG Evaluation ({len(test_cases)} cases | top_k={top_k} | use_mmr={use_mmr})...\n")

    for idx, case in enumerate(test_cases, start=1):
        # 1. Measure pure retrieval latency & ranking
        t0 = time.perf_counter()
        chunks = retieve_relevant_chunks(
            vectorstore=vectorstore,
            query=case.question,
            top_k=top_k,
            use_mmr=use_mmr,
        )
        ret_ms = round((time.perf_counter() - t0) * 1000, 2)
        retrieval_latencies.append(ret_ms)

        retrieved_pairs: List[Tuple[str, int]] = [
            (
                doc.metadata.get("source_file", ""),
                int(doc.metadata.get("page_number", -1)),
            )
            for doc in chunks
        ]

        # 2. Measure full end-to-end QA generation
        qa_out = answer_question(vectorstore=vectorstore, question=case.question, top_k=top_k)
        total_sec = qa_out["latency_sec"]
        total_latencies.append(total_sec)
        answer_text = qa_out["answer"]

        if case.is_answerable:
            target = (case.expected_file, case.expected_page)
            rank_found = None
            for rank_idx, pair in enumerate(retrieved_pairs, start=1):
                if pair == target:
                    rank_found = rank_idx
                    break

            hit = rank_found is not None
            rr = round(1.0 / rank_found, 4) if rank_found else 0.0
            has_citation = check_citation_present(answer_text)

            if hit:
                hits += 1
            if has_citation:
                citations_valid += 1
            reciprocal_ranks.append(rr)

            status_label = f"HIT (Rank #{rank_found})" if hit else "MISS"
            print(f"[{idx}/{len(test_cases)}] {status_label} | Ret: {ret_ms}ms | Total: {total_sec}s | Q: {case.question[:55]}...")

            detailed_results.append(
                {
                    **asdict(case),
                    "retrieval_hit": hit,
                    "rank": rank_found,
                    "reciprocal_rank": rr,
                    "citation_compliant": has_citation,
                    "retrieval_ms": ret_ms,
                    "total_latency_sec": total_sec,
                    "retrieved_sources": retrieved_pairs,
                }
            )
        else:
            refused_properly = check_refusal_present(answer_text)
            if refused_properly:
                refusals_valid += 1

            status_label = "ABSTAINED OK" if refused_properly else "HALLUCINATION RISK"
            print(f"[{idx}/{len(test_cases)}] {status_label} | Total: {total_sec}s | Negative Q: {case.question[:50]}...")

            detailed_results.append(
                {
                    **asdict(case),
                    "abstained_properly": refused_properly,
                    "retrieval_ms": ret_ms,
                    "total_latency_sec": total_sec,
                }
            )

    n_ans = max(len(answerable_cases), 1)
    n_unans = max(len(unanswerable_cases), 1)

    summary = {
        "config": {"top_k": top_k, "use_mmr": use_mmr, "total_cases": len(test_cases)},
        "metrics": {
            f"hit_rate_at_{top_k}_pct": round((hits / n_ans) * 100, 1) if answerable_cases else None,
            f"mrr_at_{top_k}": round(sum(reciprocal_ranks) / n_ans, 3) if answerable_cases else None,
            "citation_compliance_pct": round((citations_valid / n_ans) * 100, 1) if answerable_cases else None,
            "negative_abstention_pct": round((refusals_valid / n_unans) * 100, 1) if unanswerable_cases else None,
            "avg_retrieval_latency_ms": round(sum(retrieval_latencies) / len(retrieval_latencies), 2),
            "avg_end_to_end_latency_sec": round(sum(total_latencies) / len(total_latencies), 2),
        },
        "results": detailed_results,
    }

    print("\n" + "=" * 50)
    print("EVALUATION SUMMARY")
    print("=" * 50)
    for k, v in summary["metrics"].items():
        print(f"  {k}: {v}")
    print("=" * 50)

    if save_report_path:
        save_report_path.parent.mkdir(parents=True, exist_ok=True)
        save_report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nSaved detailed JSON report to: {save_report_path}")

    return summary


if __name__ == "__main__":
    # Replace these sample entries with 5-8 real questions from your PDFs in data/raw/
    EVAL_DATASET = [
        EvalTestCase(
            question="What is Linear Regression",
            expected_file="DSML.pdf",
            expected_page=185,
            is_answerable=True,
        ),
        EvalTestCase(
            question="What is backend?",
            expected_file="Ch07. Web Development.pdf",
            expected_page=5,
            is_answerable=True,
        ),
        EvalTestCase(
            question="What is the capital of France?",
            expected_file=None,
            expected_page=None,
            is_answerable=False,  # Tests whether the prompt prevents hallucinations
        ),
    ]

    report_file = BASE_DIR / "data" / "eval_report.json"
    evaluate_rag_pipeline(
        test_cases=EVAL_DATASET,
        top_k=TOP_K_RETRIEVAL,
        use_mmr=True,
        save_report_path=report_file,
    )