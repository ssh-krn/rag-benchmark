# DeepEval Benchmark Report — run `20261130-160255-b5f44808`

Generated: 2026-12-05T10:25:15.056054+00:00
Judge model: `Groq: openai/gpt-oss-20b -> qwen/qwen3.8-27b -> openai/gpt-oss-120b`

## Corpus
- Name: The Hundred-Page Machine Learning Book
- ChromaDB collection: `machine-learning` (376 chunks)
- LightRAG graph: `machine-learning_graph.graphml` (2188 nodes / 1989 edges)
- Dataset size: 15 golden questions

## Per-strategy results

| Strategy | Count | Failed | Faithfulness | Answer Rel. | Ctx. Precision | Ctx. Recall | Overall | Avg Latency (ms) | p95 Latency (ms) | Avg Retries |
|---|---|---|---|---|---|---|---|---|---|---|
| traditional_rag | 5 | 0 | 1.0 | 1.0 | 0.9233 | 0.9333 | 0.9642 | 23009.582 | 60828.1 | 0 |
| hybrid_rag | 9 | 0 | 1.0 | 0.9254 | 0.8302 | 0.8333 | 0.8972 | 87659.1389 | 127333.61 | 0 |
| corrective_rag | 16 | 9 | 1.0 | 0.9 | 0.381 | 0.4286 | 0.6774 | 75458.4614 | 142928.85 | 0 |
| lightrag | 15 | 12 | 1.0 | 0.8983 | 0.2461 | 0.3333 | 0.6194 | 146693.0033 | 172365.9 | 0 |
| agentic_rag | 39 | 33 | 1.0 | 0.4 | 0.5092 | 0.4667 | 0.594 | 193816.43 | 314920.95 | 1.1667 |

## Sample question comparisons

### What is supervised learning?

- **traditional_rag**: overall=1.0, faithfulness=1.0, latency=60828.1ms
- **hybrid_rag**: overall=0.9514, faithfulness=1.0, latency=46161.31ms

> 'traditional_rag' scored highest overall (1.0)

### What is the difference between classification and regression?

- **traditional_rag**: overall=0.9667, faithfulness=1.0, latency=6070.89ms
- **hybrid_rag**: overall=1.0, faithfulness=1.0, latency=73521.86ms

> 'hybrid_rag' scored highest overall (1.0)

### What does it mean for a model to overfit?

- **traditional_rag**: overall=0.9167, faithfulness=1.0, latency=6094.15ms
- **hybrid_rag**: overall=1.0, faithfulness=1.0, latency=94744.78ms

> 'hybrid_rag' scored highest overall (1.0)

### What is a hyperparameter in machine learning?

- **traditional_rag**: overall=0.9583, faithfulness=1.0, latency=6075.19ms
- **hybrid_rag**: overall=0.975, faithfulness=1.0, latency=78784.1ms

> 'hybrid_rag' scored highest overall (0.975)
