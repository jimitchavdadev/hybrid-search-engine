# Implementation Plan — `hybrid-search-engine`

## Phase 1: Scaffold, Docs & Skills
- [x] Initialize standalone git repo and GitHub remote
- [x] Install project-local skills from `skills.sh` (including `e2e-testing-patterns`)
- [x] Write `README.md`, `PLAN.md`, `STATE.md`, `AGENTS.md`

## Phase 2: Tokenizer, Inverted Index & BM25
- [x] Text tokenizer + stopword/suffix normalizer (`src/tokenizer.rs`)
- [x] Inverted index builder + BM25 min-heap top-k scorer (`src/bm25.rs`) + binary persistence (`src/persistence.rs`)

## Phase 3: Vector Index (Exact + IVF + HNSW) & Hybrid Fusion
- [x] L2-normalized 64-dim dense embedder (`src/vector/embed.rs`) + exact cosine oracle (`src/vector/exact.rs`)
- [x] Pure-Rust IVF-Flat (`src/vector/ivf.rs`) and HNSW graph (`src/vector/hnsw.rs`)
- [x] Reciprocal Rank Fusion (RRF) & alpha-weighted linear fusion (`src/fusion.rs`)

## Phase 4: 100k Real Document Benchmark & Tests
- [x] Real AG News 120k corpus fetcher (`scripts/fetch_corpus.sh`)
- [x] 100k-doc benchmark measuring indexing time, Recall@10, and p50/p95 query latency (`src/bench.rs`)
- [x] Unit + E2E tests (`tests/search_tests.rs`)
