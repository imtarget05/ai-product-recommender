# Case study: deterministic recommendations without LLM critical-path dependency

## Problem

An LLM outage or retry can make product recommendations unavailable even when
the deterministic recommendation engine is healthy. The critical path must
remain fast and reproducible while optional LLM explanation is isolated.

## Architecture

```text
request -> retrieve (SVD/ANN) -> rank -> cache -> response
                                      |
                                      +-> optional explanation
                                          -> timeout/fallback
```

The case compares a deterministic baseline and the optional-LLM path on fixed
hardware. Holdout quality is reported separately from p95 latency and outage
behavior.

## Evidence boundary

The repository has a test suite and synthetic evaluation support. This
checkpoint does not claim NDCG, diversity, p95, or LLM-outage behavior. No
paid provider or live model was used.
