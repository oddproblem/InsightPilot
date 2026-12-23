#!/usr/bin/env python3
"""Offline check of the fallback query router. No database or API key is used by it.

The live agent asks an LLM to choose a route and uses these regex rules when the
reply cannot be parsed. This measures the rules only. It does not measure
retrieval (see run_retrieval_eval.py) or answer faithfulness (not measured).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.graph.routing import classify_query_route

EVALS = Path(__file__).resolve().parent


def _load(name: str) -> list[dict[str, str]]:
    lines = (EVALS / name).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def main() -> int:
    samples = [(s["query"], s["expected_route"]) for s in _load("routing_dataset.jsonl")]
    samples += [(s["query"], "document_search") for s in _load("dataset.jsonl")]
    records = [
        {"query": q, "expected": e, "predicted": classify_query_route(q)} for q, e in samples
    ]
    correct = sum(r["expected"] == r["predicted"] for r in records)
    scorecard = {
        "queries": len(records),
        "correct": correct,
        "fallback_routing_accuracy": round(correct / len(records), 4),
    }
    out = EVALS / "results" / "routing.json"
    out.write_text(json.dumps({"scorecard": scorecard, "records": records}, indent=2) + "\n")
    print(json.dumps(scorecard, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
