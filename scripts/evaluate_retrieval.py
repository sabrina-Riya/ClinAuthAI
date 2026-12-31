"""Score policy retrieval against data/evaluation/retrieval_eval_set.json.

Usage: python scripts/evaluate_retrieval.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.retrieval.policy_chunker import load_chunks  # noqa: E402
from src.retrieval.retriever import METHODS, PolicyRetriever  # noqa: E402

EVAL_PATH = ROOT / "data/evaluation/retrieval_eval_set.json"
OUTPUT_PATH = ROOT / "results/metrics/retrieval_metrics.json"


def score(ranked: list[str], relevant: list[str]) -> dict[str, float]:
    wanted = set(relevant)
    if not wanted:
        raise ValueError("a query needs at least one relevant chunk")
    first = next((i for i, c in enumerate(ranked, 1) if c in wanted), None)
    return {"recall@3": len(wanted & set(ranked[:3])) / len(wanted),
            "recall@5": len(wanted & set(ranked[:5])) / len(wanted),
            "precision@3": len(wanted & set(ranked[:3])) / 3,
            "mrr": 1 / first if first else 0.0}


def main() -> None:
    chunks = load_chunks()
    data = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    known = {c.chunk_id for c in chunks}
    for query in data["queries"]:
        unknown = set(query["relevant_chunk_ids"]) - known
        if unknown:
            raise ValueError(f"{query['query_id']}: unknown chunk IDs {sorted(unknown)}")
    retriever = PolicyRetriever(chunks)
    methods, per_query = {}, {}
    for method in METHODS:
        rows = []
        for query in data["queries"]:
            ranked = [p.chunk_id for p in
                      retriever.search(query["query"], method=method, top_k=len(chunks))]
            rows.append({"query_id": query["query_id"], "top5": ranked[:5],
                         **score(ranked, query["relevant_chunk_ids"])})
        methods[method] = {key: round(sum(r[key] for r in rows) / len(rows), 4)
                           for key in ("recall@3", "recall@5", "precision@3", "mrr")}
        per_query[method] = rows
    report = {
        "policy_id": data["policy_id"], "version": data["version"],
        "num_queries": len(data["queries"]), "num_chunks": len(chunks),
        "vector_backend": retriever.vector_backend,
        "embedding_fallback_reason": retriever.fallback_reason,
        "semantic_retrieval_evaluated": retriever.fallback_reason is None,
        "eval_set_status": data["verification_status"],
        "eval_set_authoring": data["authoring"],
        "mrr_cutoff": "full ranking", "methods": methods, "per_query": per_query}
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"vector backend: {retriever.vector_backend}")
    for name, values in methods.items():
        print(f"{name:7s} " + "  ".join(f"{k}={v:.3f}" for k, v in values.items()))


if __name__ == "__main__":
    main()
