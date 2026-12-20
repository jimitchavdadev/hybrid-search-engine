# hybrid-search-engine

A **hybrid keyword + vector search engine** built from scratch in **Rust** — no Pinecone, no Qdrant, no Elasticsearch wrappers.

## Why Rust?
- Zero-overhead inverted index posting list traversal and BM25 scoring.
- Contiguous `f32` vector matrix + custom **HNSW (Hierarchical Navigable Small World)** approximate nearest-neighbor graph and **exact flat cosine baseline** for rigorous recall@k vs latency benchmarking.
- Tiny binary (< 5 MB release) and controlled memory footprint to easily benchmark **100,000 real documents** well below the 1 GB folder cap.

## Architecture
1. **Tokenizer & Text Pipeline**:
   - ASCII/Unicode lowercasing, punctuation tokenization, stopword filtering, and lightweight suffix normalization.
   - Deterministic dense feature-hashing + n-gram TF-IDF dense embedder (plus support for ingesting external float32 embeddings) so 100k real documents can be indexed end-to-end with zero external API keys.
2. **Inverted Index & BM25**:
   - Term dictionary (`HashMap<String, TermMeta>`), compressed/compact postings (`(doc_id, tf)`), document length table, and `BM25` scoring (`k1 = 1.2`, `b = 0.75`) with min-heap top-k extraction.
3. **Vector Index (Exact + HNSW ANN)**:
   - L2-normalized dense `f32` vector store.
   - Exact brute-force cosine search (ground-truth oracle for Recall@k measurement).
   - Pure-Rust **HNSW** graph index (`M`, `ef_construction`, `ef_search`) with multi-layer greedy routing and beam search.
4. **Hybrid Rank Fusion**:
   - **Reciprocal Rank Fusion (RRF)**: `sum(1 / (k + rank_i))`
   - **Weighted Linear Score Fusion**: min-max normalized `alpha * norm_vec + (1 - alpha) * norm_bm25`
5. **100k Real Corpus Benchmark**:
   - Real public corpus fetcher (`scripts/fetch_corpus.py`, e.g., HuggingFace/Wikipedia/AG-News/DBpedia or StackExchange real text corpus capped safely under ~150 MB) + CLI `bench` measuring indexing throughput, index disk size, Recall@10 (HNSW vs Exact), and p50/p95/p99 query latency across BM25, Vector Exact, Vector HNSW, and Hybrid RRF.

## Quickstart
```bash
cargo test
./scripts/fetch_corpus.py --limit 100000 --out data/corpus_100k.jsonl
cargo run --release -- bench --corpus data/corpus_100k.jsonl --queries 200 --top-k 10
```

## Git Workflow
- Never commit directly to `main`.
- Implement phases on a feature branch, run tests & 100k benchmark, then merge into `main`.
