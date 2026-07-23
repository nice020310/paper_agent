# Day 3 Rerank and Relevance Gate Evaluation

## Setup

- Recall: BM25 + `all-MiniLM-L6-v2`, fused with RRF.
- Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`, CPU, max length 512.
- Candidate count: Hybrid Top-10; final output: Top-3.
- Gate threshold: `0.000042`, calibrated on 10 positive and 10 hard-negative pairs.
- Selection rule: maximize recall while precision is at least 0.90.

Sigmoid outputs are model scores, not calibrated probabilities. The threshold is
specific to this model and small demonstration dataset.

## Results

| Mode | Recall@3 | MRR | Top-1 accuracy |
|---|---:|---:|---:|
| Hybrid RRF | 1.000 | 0.917 | 0.833 |
| Hybrid + Cross-Encoder | 0.833 | 0.833 | 0.833 |

The five English positive cases remained correct. The English cross-encoder
failed on the Chinese-query/English-document case and moved the relevant chunk
out of Top-3. Reranking therefore does not automatically fix multilingual
retrieval and can reduce quality when its language capability does not match the
traffic.

The relevance gate refused three of four out-of-knowledge questions:

| Metric | Result |
|---|---:|
| Refusal precision | 1.000 |
| Refusal recall | 0.750 |
| False-answer rate | 0.250 |

The missed negative was the Kubernetes-version question. This is a useful hard
negative for the next calibration-set revision.

Warm CPU rerank latency across ten queries was about 164.3 ms mean, 164.5 ms
median, and 183.7 ms p95. Model download and cold loading are excluded.

## Conclusions

- Cross-Encoder reranking is implemented, but this six-query retrieval result
  does not prove a quality gain.
- The gate reduces unsupported answers, while one false answer remains.
- Query translation or a multilingual reranker should be evaluated before
  serving Chinese queries over English papers.
- Production calibration needs a larger, traffic-like labeled dataset and
  separate thresholds per model/version.

Run the deterministic test suite and real-model evaluation separately:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe examples\calibrate_reranker_threshold.py
.\.venv\Scripts\python.exe examples\evaluate_rerank_day3.py
```
