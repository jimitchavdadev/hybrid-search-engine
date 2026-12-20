# AGENTS.md — `hybrid-search-engine`

## Resume Protocol
When opening this repository in a new session:
1. Read `STATE.md` and `PLAN.md` immediately to resume from the exact checkpoint.
2. Check `git status` and `git branch -a`.

## Rules
- **From Scratch**: Do not wrap Tantivy, Lucene, Faiss, Qdrant, or Pinecone. Inverted index, BM25, vector ANN (HNSW), and fusion must be implemented from scratch in Rust.
- **Branching**: Never commit directly to `main`. Implement phases on a feature branch, test & benchmark, then merge into `main`.
- **Self-Contained Isolation**: Keep everything inside this directory; never share datasets or code with sibling folders.
- **Size Cap**: Keep total directory size strictly under **1 GB** (`du -sh .`). Large corpora in `data/` are `.gitignore`d.

## Installed Local Skills (`.agents/skills/`)
- `rust-best-practices`
- `index-design`
- `tail-latency`
- `coordinated-omission`
- `e2e-testing-patterns`
- `technical-writing`
