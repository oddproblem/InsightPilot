# Evaluation

Two scripts, each reporting only what it measures.

| Script | Measures | Needs |
|---|---|---|
| `evals/run_evaluation.py` | Accuracy of the **fallback** regex router on 42 queries | nothing |
| `evals/run_retrieval_eval.py` | MRR, Hit@K, Recall@K, Precision@K on 36 questions | PostgreSQL + pgvector, embedding API key |

The agent normally asks an LLM to choose a route; that path is not evaluated here.

## Data

- `evals/data/`: hand-prepared excerpts of the Apple, Microsoft and NVIDIA 10-K filings (23 chunks at 750 characters, 100 overlap).
- `evals/dataset.jsonl`: 36 questions with answers and gold chunks as `<file>#<chunk index>`.
- `evals/routing_dataset.jsonl`: 6 queries covering the other routes.

## Results

- `evals/results/retrieval_recorded.json`: the recorded run quoted in the README.
- `evals/results/routing.json`: the router check.

## Limits

- The corpus is tiny, so scores are optimistic compared with full filings.
- Questions and gold labels were written by the author, not independently.
- Answer faithfulness and refusal behaviour are **not** measured.
