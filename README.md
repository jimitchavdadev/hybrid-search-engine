# hybrid-search-engine

`hybrid-search-engine` is a standalone keyword and vector search engine written in Rust using only the standard library. It builds an inverted index with BM25 scoring alongside exact flat cosine, Inverted File (IVF), and Hierarchical Navigable Small World (HNSW) vector indexes, then combines rankings with Reciprocal Rank Fusion (RRF) or min-max normalized linear blending.

Read [ARCHITECTURE.md](ARCHITECTURE.md) for the index layouts, IVF and HNSW algorithms, binary persistence format, and recall/latency trade-offs.

## Purpose and scope

Vector database wrappers hide how inverted posting lists, IDF weighting, cluster pruning, graph navigation, and rank fusion actually interact on real text. Implementing all three retrieval structures side by side in Rust exposes exact memory footprints, build times, and Recall@k vs query latency curves.

The engine includes a built-in 64-dimensional L2-normalized feature-hashing text embedder and an AG News CSV loader so 100,000 real documents can be indexed and benchmarked locally with zero external API keys.

## Build and quickstart

Requirements: Rust toolchain (`cargo`) and `curl` to download the 120k AG News corpus (`~29 MB`).

```bash
cargo test
./scripts/fetch_corpus.sh
cargo run --release -- bench --corpus data/ag_news_train.csv --limit 100000 --queries 100 --top-k 10
cargo run --release -- query --corpus data/ag_news_train.csv --q "oil prices and stock market" --top-k 5
```

## CLI reference

| Subcommand | Flags | Description |
|---|---|---|
| `bench` | `--corpus`, `--limit` (`100000`), `--queries` (`100`), `--top-k` (`10`) | Builds BM25, Exact, IVF, and HNSW indexes and measures build time, Recall@k, and p50/p95 query latency |
| `query` | `--corpus`, `--q`, `--limit` (`100000`), `--top-k` (`10`) | Indexes the corpus and prints top RRF hybrid matches with doc IDs and titles |

## Verification and 100k document benchmark

Run unit and recall tests:

```bash
cargo test
```

All 3 tests pass, verifying tokenizer normalization and BM25 IDF ordering, IVF (`>= 8/10`) and HNSW (`>= 8/10`) recall against exact cosine search on 300 clustered documents, RRF/linear fusion ordering, and binary index save/load roundtrips.

Running `bench` in release mode on 100,000 real AG News documents (`100` queries, `top_k = 10`, Intel Core i5-8350U) measured:

- Indexing time: BM25 + Exact `1644.6 ms`; IVF (256 centroids, 8 iterations) `481.8 ms`; HNSW (first 20,000 docs, `M=12`, `ef_construction=40`) `2816.9 ms`
- `BM25`: `p50 = 592.4 us`, `p95 = 2249.1 us`
- `Vector Exact`: `p50 = 2351.6 us`, `p95 = 3356.8 us`, `Recall@10 = 1.000`
- `Vector IVF (n_probe=32)`: `p50 = 807.4 us`, `p95 = 1282.8 us`, `Recall@10 = 0.738`
- `Hybrid RRF fusion`: `p50 = 6.5 us`, `p95 = 8.9 us` overhead on top of candidate lists
