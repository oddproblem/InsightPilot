#!/usr/bin/env python3
"""Ingest the sample filings and measure retrieval against live PostgreSQL + pgvector.

Needs DATABASE_URL and an embedding API key. It deletes and re-creates the rows of the
"sec_eval_benchmark" tenant only. Gold labels are "<file>#<chunk index>", so anyone can
re-run it; they depend on the chunk size and overlap below.
"""

import json
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import config
from app.db.connection import close_pool, db_conn, init_pool
from app.evaluation.retrieval import calculate_retrieval_metrics
from app.rag.retriever import retrieve_relevant_chunks
from app.services.document_service import DocumentService

EVALS = Path(__file__).resolve().parent
TENANT = "sec_eval_benchmark"
CHUNK_SIZE, CHUNK_OVERLAP = 750, 100


def ingest() -> int:
    with db_conn() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM documents WHERE tenant_id = %s", (TENANT,))
    service = DocumentService()
    total = 0
    for path in sorted((EVALS / "data").glob("*.md")):
        response = service.ingest(
            file_bytes=path.read_bytes(),
            filename=path.name,
            tenant_id=TENANT,
            document_name=path.stem,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )
        total += response.chunks_indexed
    return total


def score(ranked: dict[str, list[str]], samples: list[dict[str, Any]]) -> dict[str, float]:
    """Aggregate metrics from each question's ranked chunk keys."""
    card: dict[str, float] = {}
    n = len(samples)
    for k in (1, 3, 5, 10):
        rows = [
            calculate_retrieval_metrics(ranked[s["sample_id"]], s["gold_chunks"], k=k)
            for s in samples
        ]
        card[f"hit_rate_at_{k}"] = round(sum(r["mrr"] > 0 for r in rows) / n, 4)
        card[f"recall_at_{k}"] = round(sum(r["recall_at_k"] for r in rows) / n, 4)
        card[f"precision_at_{k}"] = round(sum(r["precision_at_k"] for r in rows) / n, 4)
    reciprocal = []
    for s in samples:
        hits = [i for i, key in enumerate(ranked[s["sample_id"]], 1) if key in s["gold_chunks"]]
        reciprocal.append(1 / hits[0] if hits else 0.0)
    card["mrr"] = round(sum(reciprocal) / n, 4)
    return card


def load_samples() -> list[dict[str, Any]]:
    lines = (EVALS / "dataset.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def main() -> int:
    init_pool()
    try:
        chunks = ingest()
        samples = load_samples()
        ranked: dict[str, list[str]] = {}
        started = time.perf_counter()
        for s in samples:
            found = retrieve_relevant_chunks(s["query"], tenant_id=TENANT, top_k=10)
            ranked[s["sample_id"]] = [
                f"{c['source']}#{c['metadata']['chunk_index']}" for c in found
            ]
        latency = (time.perf_counter() - started) * 1000 / len(samples)
    finally:
        close_pool()
    result = {
        "run_date": date.today().isoformat(),
        "embedding_model": config.embedding_model,
        "corpus_chunks": chunks,
        "questions": len(samples),
        "scorecard": score(ranked, samples),
        "average_query_latency_ms": round(latency, 1),
        "ranked": ranked,
    }
    out = EVALS / "results" / "retrieval.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["scorecard"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
