# Interview guide

## 60-second answer

The recommendation engine is traditional ML and remains the authority.
The LLM is optional for explanation/search and cannot change the critical
path or retry budget. The proof is a deterministic holdout plus fixed-hardware
latency and outage tests with Qdrant/provider failure.

## Questions

- Why keep LLMs outside the critical path? Retrieval/ranking correctness and
  SLA should not depend on a non-deterministic, externally billed service.
- What is the baseline? Deterministic SVD/ANN/multiobjective ranking.
- What is not proven? Production p95, real-data NDCG, provider quality, and
  cloud availability.
