# Project State — `hybrid-search-engine`

- **Status**: Phase 1 Complete (Scaffold, docs, skills on `main`; ready to branch for Phase 2–4)
- **Active Branch**: `main`
- **Last Verified Command**: `npx skills add` audit checks passed
- **Folder Size Cap**: < 1 GB (currently < 1 MB)

## Where We Left Off
Project scaffold, documentation, and local skills (`rust-best-practices`, `index-design`, `tail-latency`, `coordinated-omission`) are ready. Next step is branching from `main` to build the BM25 inverted index, HNSW vector index, hybrid fusion, and 100k-document recall/latency benchmark.

## Resume Checklist
1. Read `PLAN.md` and check current git branch (`git status && git branch -a`).
2. Run `cargo test`.
3. Run `./scripts/fetch_corpus.py` (if `data/corpus_100k.jsonl` is not present) and `cargo run --release -- bench`.
