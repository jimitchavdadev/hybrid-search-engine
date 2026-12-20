# Project State — `hybrid-search-engine`

- **Status**: Phases 1–4 Complete, benchmarked on 100,000 real AG News documents, and merged to `main`
- **Active Branch**: `main` (merged from `feat/implementation-phases`)
- **Last Verified Commands**:
  - `cargo test`: 3/3 passed (`test_tokenizer_and_bm25_ranking`, `test_vector_exact_ivf_and_hnsw_recall`, `test_hybrid_fusion_and_persistence_roundtrip`)
  - `cargo run --release -- bench --corpus data/ag_news_train.csv --limit 100000 --queries 100 --top-k 10`:
    - Index 100k docs: BM25+Exact `1644.6 ms` | IVF(256 lists) `481.8 ms`
    - BM25: `p50=592.4 us`, `p95=2249.1 us`
    - Vector Exact: `p50=2351.6 us`, `p95=3356.8 us` (`Recall@10 = 1.000`)
    - Vector IVF (`n_probe=32`): `p50=807.4 us`, `p95=1282.8 us` (`Recall@10 = 0.738`)
    - Hybrid RRF fusion overhead: `p50=6.5 us`, `p95=8.9 us`
- **Folder Size Cap**: < 1 GB (currently `67M` including `data/ag_news_train.csv` and `target/`)

## Where We Left Off
Pure-Rust inverted index (BM25), exact + IVF + HNSW vector indexes, RRF/linear fusion, binary persistence, and 100k-doc benchmark are complete and verified.

## Resume Checklist & Next Ideas
1. Run `cargo test` and `./scripts/fetch_corpus.sh` (if `data/ag_news_train.csv` is missing).
2. Next ideas: sweep `n_probe=64` vs `HNSW(ef_search=64)` on full 100k docs, and add SIMD (`std::arch::x86_64`) dot product + varint delta-encoded postings compression.
