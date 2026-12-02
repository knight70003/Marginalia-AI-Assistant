"""Retrieval evaluation for the hybrid RAG app: Hybrid RRF vs Hybrid RRF + CrossEncoder.

Examples (run from the `evaluation` folder):
  python evaluate.py --source "ML(doc).pdf" --default-source "ML(doc).pdf"   # one document
  python evaluate.py --source all --default-source "ML(doc).pdf"             # every uploaded document

Dataset items (results.json) look like:
  {"question": "...", "expected_page": 12, "source": "ML(doc).pdf"}
`source` is optional per item; --default-source fills it in for items that lack it.
"""
import argparse
import json
import math
import re
import sys
import time
from itertools import zip_longest
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
for p in (PROJECT_ROOT, BASE_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from hybrid_rag.app2 import HybridPDFRAG  # noqa: E402
from langchain_core.documents import Document  # noqa: E402

BM25_NOTE = "per-document hybrid (BM25 + dense, RRF) pooled, then cross-encoder rerank"


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="all", help="PDF filename to evaluate, or 'all' (default)")
    ap.add_argument("--default-source", default=None, help="source for dataset items that have no 'source'")
    ap.add_argument("--dataset", default=str(BASE_DIR / "results.json"))
    ap.add_argument("--output", default=str(BASE_DIR / "reranking_results.json"))
    ap.add_argument("--chroma", default=str(PROJECT_ROOT / "hybrid_rag" / "Chroma_db"),
                    help="Chroma folder used by the web app (the uploaded documents)")
    ap.add_argument("--collection", default="hybrid_pdf_kb")
    ap.add_argument("--candidate-k", type=int, default=20)
    ap.add_argument("--final-k", type=int, default=5)
    ap.add_argument("--page-offset", type=int, default=0,
                    help="added to expected pages (use if dataset pages are printed book pages, not PDF pages)")
    return ap.parse_args()


# ---------- dataset ----------
def load_dataset(path: str) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = data.get("questions") or data.get("data") or data.get("examples")
    if not data:
        raise ValueError("No evaluation questions found.")
    return data


def get_relevant_pages(item: dict[str, Any], offset: int) -> set[int]:
    expected = (item.get("expected_pages") or item.get("expected_page")
                or item.get("relevant_pages") or item.get("relevant_page")
                or item.get("ground_truth_pages"))
    if expected is None:
        raise ValueError(f"Expected page missing in question: {item}")
    if not isinstance(expected, list):
        expected = [expected]
    pages: set[int] = set()
    for v in expected:
        if isinstance(v, (int, float)):
            pages.add(int(v) + offset)
        elif isinstance(v, str):
            pages.update(int(n) + offset for n in re.findall(r"\d+", v))
    if not pages:
        raise ValueError(f"Invalid expected page value: {expected}")
    return pages


# ---------- retrieval helpers ----------
def doc_key(doc: Document) -> str:
    m = doc.metadata
    return str(m.get("chunk_id") or f"{m.get('source')}::{m.get('page')}::{hash(doc.page_content)}")


def dedup(docs: list[Document]) -> list[Document]:
    seen, out = set(), []
    for d in docs:
        k = doc_key(d)
        if k not in seen:
            seen.add(k)
            out.append(d)
    return out


def locations(docs: list[Document]) -> list[tuple[str, int]]:
    """Unique (source, page) pairs in rank order."""
    out, seen = [], set()
    for d in docs:
        loc = (d.metadata.get("source"), d.metadata.get("page"))
        if loc[1] is not None and loc not in seen:
            seen.add(loc)
            out.append(loc)
    return out


def metrics(locs, pages: set[int], src: str | None, k: int) -> dict[str, float]:
    flags = [(p in pages) and (src is None or s == src) for s, p in locs[:k]]
    rel = sum(flags)
    mrr = next((1.0 / r for r, f in enumerate(flags, 1) if f), 0.0)
    dcg = sum(1.0 / math.log2(r + 1) for r, f in enumerate(flags, 1) if f)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(pages), k) + 1))
    return {
        "precision": rel / k,
        "recall": rel / len(pages) if pages else 0.0,
        "hit_rate": 1.0 if rel else 0.0,
        "mrr": mrr,
        "ndcg": dcg / idcg if idcg else 0.0,
    }


def avg(xs):
    return sum(xs) / len(xs) if xs else 0.0


# ---------- main ----------
def main() -> None:
    args = parse_args()
    K, CK = args.final_k, args.candidate_k

    print("\nInitializing HybridPDFRAG...")
    rag = HybridPDFRAG(persist_dir=args.chroma, collection_name=args.collection)
    available = sorted({d.metadata["source"] for d in rag.all_chunks if d.metadata.get("source")})
    if not available:
        sys.exit(f"No documents found in {args.chroma}. Upload PDFs in the web app first.")

    if args.source == "all":
        scope = available
    elif args.source in available:
        scope = [args.source]
    else:
        sys.exit(f"'{args.source}' is not indexed. Available: {available}")

    per_doc = max(5, CK // len(scope))
    retrievers = {
        s: rag.build_retriever(candidate_k=per_doc, use_reranker=False,
                               search_kwargs={"filter": {"source": s}})
        for s in scope
    }

    # pick the questions that belong to the chosen scope
    items = []
    for it in load_dataset(args.dataset):
        src = it.get("source") or args.default_source
        if args.source != "all":
            if src is None:
                src = args.source  # legacy item without a source: assume it belongs to the selected PDF
            elif src != args.source:
                continue
        items.append((it, src))
    if not items:
        sys.exit("No dataset questions match the selected document. Check the 'source' field / --default-source.")

    print(f"Scope               : {scope}")
    print(f"Indexed chunks      : {len(rag.all_chunks)}")
    print(f"Evaluation questions: {len(items)}")
    if any(src is None for _, src in items):
        print("Note: some questions have no source; they are matched by page number only.")

    pre, post = {k: [] for k in ("precision", "recall", "hit_rate", "mrr", "ndcg")}, {}
    post = {k: [] for k in pre}
    cand_hits, t_hybrid, t_rerank, details = [], [], [], []

    for i, (item, src) in enumerate(items, 1):
        question = item.get("question") or item.get("query") or item.get("user_query")
        if not question:
            raise ValueError(f"Question missing at index {i}")
        pages = get_relevant_pages(item, args.page_offset)

        t0 = time.perf_counter()
        by_src = {s: r.invoke(question) for s, r in retrievers.items()}
        t_h = time.perf_counter() - t0
        t_hybrid.append(t_h)

        pool = dedup([d for docs in by_src.values() for d in docs])
        interleaved = dedup([d for grp in zip_longest(*by_src.values()) for d in grp if d is not None])
        cand_locs = locations(pool)
        cand_hits.append(1.0 if metrics(cand_locs, pages, src, len(cand_locs) or 1)["hit_rate"] else 0.0)

        pre_docs = interleaved[:K]
        pre_locs = locations(pre_docs)
        pre_m = metrics(pre_locs, pages, src, K)

        t1 = time.perf_counter()
        scores = rag.compressor.model.score([(question, d.page_content) for d in pool]) if pool else []
        ranked = sorted(zip(pool, scores), key=lambda x: float(x[1]), reverse=True)[:K]
        t_r = time.perf_counter() - t1
        t_rerank.append(t_r)

        post_locs = locations([d for d, _ in ranked])
        post_m = metrics(post_locs, pages, src, K)

        for k in pre:
            pre[k].append(pre_m[k])
            post[k].append(post_m[k])

        mark = "HIT " if post_m["hit_rate"] else "miss"
        print(f"[{i:>2}/{len(items)}] {mark} expected p.{sorted(pages)} | got {post_locs[:K]} | {question[:60]}")

        details.append({
            "question": question,
            "expected_source": src,
            "expected_pages": sorted(pages),
            "candidate_pool_locations": cand_locs,
            "pre_rerank_top_locations": pre_locs,
            "post_rerank_top_locations": post_locs,
            "rerank_scores": [float(s) for _, s in ranked],
            "pre_rerank_metrics": pre_m,
            "post_rerank_metrics": post_m,
            "hybrid_retrieval_latency": t_h,
            "reranking_latency": t_r,
        })

    summary = {
        "scope": scope,
        "retrieval": BM25_NOTE,
        "total_questions": len(items),
        "candidate_k": CK,
        "final_k": K,
        "page_offset": args.page_offset,
        "candidate_pool_hit_rate": avg(cand_hits),
        "hybrid_rrf_only": {f"average_{k}": avg(v) for k, v in pre.items()},
        "hybrid_rrf_plus_reranker": {f"average_{k}": avg(v) for k, v in post.items()},
        "average_hybrid_retrieval_latency": avg(t_hybrid),
        "average_reranking_latency": avg(t_rerank),
        "question_results": details,
    }

    print("\n" + "=" * 60)
    print(f"  EVALUATION  |  scope: {', '.join(scope)}")
    print("=" * 60)
    print(f"Questions: {len(items)} | Candidate pool hit rate: {summary['candidate_pool_hit_rate']:.4f}")
    print(f"{'Metric':<14}| {'Hybrid RRF':<12}| Hybrid + Reranker")
    print("-" * 60)
    for k in pre:
        print(f"{k + '@' + str(K) if k in ('precision', 'recall', 'ndcg') else k:<14}| {avg(pre[k]):<12.4f}| {avg(post[k]):.4f}")
    print("-" * 60)
    print(f"Avg hybrid latency: {avg(t_hybrid):.3f}s | Avg rerank latency: {avg(t_rerank):.3f}s")

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)
    print(f"\nDetailed results saved to: {args.output}")


if __name__ == "__main__":
    main()