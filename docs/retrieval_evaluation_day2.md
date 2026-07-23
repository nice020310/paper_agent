# Day 2 Retrieval Evaluation

## Goal

Compare the original dense-only retrieval with BM25 + dense retrieval fused by Reciprocal Rank Fusion (RRF).

## Setup

- Dense model: `all-MiniLM-L6-v2`
- Sparse retriever: BM25
- Fusion: `sum(1 / (60 + rank))`
- Final results: Top-3
- Initial candidates per route: `min(corpus_size, max(10, final_top_k * 3))`
- Dataset: six labeled questions covering exact identifiers, metrics, semantic paraphrases, storage choices, compound intent, and a Chinese-to-English query.

## Results

| Mode | Recall@3 | MRR | Top-1 accuracy |
|---|---:|---:|---:|
| Dense | 0.833 | 0.750 | 0.667 |
| Hybrid | 1.000 | 0.917 | 0.833 |

The exact identifier `ZXQ-9471` was outside the dense Top-3 but was recovered by BM25 and promoted by RRF. This is the clearest lexical-retrieval improvement.

The semantic paraphrase was retrieved through the dense route, showing why sparse retrieval cannot replace embeddings.

## Known Limits

- The Chinese-to-English query retrieved the relevant chunk at rank 2 instead of rank 1 in both modes. `all-MiniLM-L6-v2` is not a strong multilingual model.
- RRF uses ranks rather than query-document interaction, so it cannot replace a cross-encoder reranker.
- The evaluation set is intentionally small and demonstrates behavior rather than statistical significance.
- No relevance threshold exists yet, so unrelated queries can still receive Top-K candidates.

Run the evaluation from the repository root:

```powershell
.\.venv\Scripts\python.exe -m examples.evaluate_hybrid_retrieval
```
