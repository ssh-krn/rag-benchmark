# DeepEval Benchmark Report — run `20261130-144440-d5db27f0`

Generated: 2026-11-30T09:35:26.429992+00:00
Judge model: `Groq: openai/gpt-oss-20b -> qwen/qwen3.8-27b -> openai/gpt-oss-120b`

## Corpus
- Name: The Hundred-Page Machine Learning Book
- ChromaDB collection: `machine-learning` (376 chunks)
- LightRAG graph: `machine-learning_graph.graphml` (2188 nodes / 1989 edges)
- Dataset size: 15 golden questions

## Per-strategy results

| Strategy | Count | Faithfulness | Answer Rel. | Ctx. Precision | Ctx. Recall | Overall | Avg Latency (ms) | p95 Latency (ms) | Avg Retries |
|---|---|---|---|---|---|---|---|---|---|
| traditional_rag | 15 | 0.9846 | 0.9861 | 0.6671 | 0.6389 | 0.8192 | 79673.07 | 122613.02 | 0 |

## Sample question comparisons

### What is supervised learning?

- **traditional_rag**: overall=1.0, faithfulness=1.0, latency=34403.1ms

> 'traditional_rag' scored highest overall (1.0)

### What is the difference between classification and regression?

- **traditional_rag**: overall=0.9667, faithfulness=1.0, latency=121337.53ms

> 'traditional_rag' scored highest overall (0.9667)

### What does it mean for a model to overfit?

- **traditional_rag**: overall=0.9167, faithfulness=1.0, latency=126118.43ms

> 'traditional_rag' scored highest overall (0.9167)

### What is a hyperparameter in machine learning?

- **traditional_rag**: overall=0.9583, faithfulness=1.0, latency=93487.56ms

> 'traditional_rag' scored highest overall (0.9583)
