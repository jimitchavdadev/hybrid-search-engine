# Implementation Plan — `hybrid-search-engine`

## Phase 1: Scaffold, Docs & Skills
- [x] Initialize standalone git repo and GitHub remote
- [x] Install project-local skills from `skills.sh`
- [x] Write `README.md`, `PLAN.md`, `STATE.md`, `AGENTS.md`

## Phase 2: Tokenizer, Inverted Index & BM25
- [ ] Text tokenizer + stopword/stemmer pipeline
- [ ] Inverted index builder + BM25 top-k scorer + binary disk serialization

## Phase 3: Vector Index (Exact + HNSW) & Hybrid Fusion
- [ ] L2-normalized vector store + exact cosine oracle
- [ ] Pure-Rust HNSW graph (`M`, `ef_construction`, `ef_search`)
- [ ] Reciprocal Rank Fusion (RRF) & alpha-weighted linear fusion

## Phase 4: 100k Real Document Benchmark & Tests
- [ ] Real 100k-document corpus downloader (`< 200 MB` disk footprint)
- [ ] Benchmark suite measuring Recall@10, p50/p95/p99 latency, and QPS for BM25, Exact, HNSW, and Hybrid
- [ ] Unit + integration tests verifying BM25 math, HNSW recall vs exact, RRF ordering, and persistence roundtrip
