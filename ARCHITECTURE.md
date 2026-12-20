# System architecture

`hybrid-search-engine` pairs a lexical inverted index with three dense vector retrieval backends and merges their ranked lists without external dependencies.

## Retrieval pipeline

```
Document text
   |-- tokenize() ------------------> Bm25Index (HashMap<term, Vec<Posting>>, doc_lengths, avg_dl)
   +-- embed_text() -> [f32; 64] ---> ExactVectorIndex (contiguous f32 matrix)
                                         |-- IvfIndex (256 k-means centroids -> cluster posting lists)
                                         +-- HnswIndex (multi-layer neighbor lists, M=12)

Query text
   |-- bm25.search(q, k) ---------------------+
   +-- ivf.search / exact.search / hnsw.search +--> rrf_fuse() or linear_fuse() --> top_k (doc_id, score)
```

## Code architecture

| File | Responsibility | Key symbols |
|---|---|---|
| `src/tokenizer.rs` | ASCII lowercasing, stopword removal, suffix stripping (`-ing`, `-ed`, `-s`) | `tokenize` |
| `src/bm25.rs` | Inverted posting lists, IDF calculation, min-heap top-k BM25 scorer | `Bm25Index`, `Posting` |
| `src/vector/embed.rs` | 64-dim FNV-1a signed feature projection and 4-way unrolled dot product | `embed_text`, `dot_product`, `EMBED_DIM` |
| `src/vector/exact.rs` | Flat contiguous `Vec<f32>` storage and exact brute-force top-k search | `ExactVectorIndex` |
| `src/vector/ivf.rs` | Stride-sampled k-means training and `select_nth_unstable` multi-probe search | `IvfIndex` |
| `src/vector/hnsw.rs` | Hierarchical multi-layer graph insertion and greedy/beam layer search | `HnswIndex` |
| `src/fusion.rs` | Reciprocal Rank Fusion and min-max normalized alpha blending | `rrf_fuse`, `linear_fuse` |
| `src/persistence.rs` | Binary `HSEI` index serializer and reader for BM25 + dense vectors | `save_index`, `load_index` |
| `src/corpus.rs` | Quoted CSV reader for AG News datasets | `load_ag_news_csv`, `Document` |
| `src/bench.rs` | Latency percentiles, Recall@k against exact oracle, and sample query output | `run_benchmark` |
| `src/main.rs` | `bench` and `query` CLI dispatch | `main` |

## Scoring and ANN parameters

- **BM25**: Uses `k1 = 1.2`, `b = 0.75`, and `idf = ln((N - df + 0.5) / (df + 0.5) + 1.0)`.
- **IVF**: Trains `256` centroids over a deterministic stride sample (`max 8,192` vectors) for 8 iterations, assigns all `100,000` vectors to nearest centroids, and probes the top `32` clusters (`12.5%` of clusters) at query time. On 100k AG News documents that cuts exact scan latency roughly 2.9x at `p50` (`2351.6 us` down to `807.4 us`) while retaining `0.738` `Recall@10`.
- **HNSW**: Samples node levels exponentially up to level `6`, connects `M` neighbors on upper layers and `2*M` on layer `0` using `ef_construction = 40`, and performs greedy descent from the top entry node down to layer `1` followed by beam search on layer `0`.
- **Fusion**: `rrf_fuse` sums `1.0 / (k + rank + 1)` (`k = 60.0`), removing score-scale mismatch between unbounded BM25 scores and `[-1, 1]` cosine similarities.

## Design choices and known limits

- **Deterministic hashing embedder vs neural encoder**: Embedding unigrams, bigrams, and character trigrams into `64` dimensions keeps total 100k vector RAM at `25.6 MB` and indexes 100k documents in `1.64 s` without downloading transformer weights, though retrieval remains lexical-distributional rather than conceptual.
- **Uncompressed posting lists**: Storing `Vec<Posting { doc_id: u32, tf: u32 }>` uses 8 bytes per posting instead of delta/varint compression; this simplifies persistence (`HSEI` binary format) while keeping 100k news abstracts well under `100 MB`.
- **Static build model**: `Bm25Index` and `IvfIndex` assume batch ingestion before `finalize()`/`build()` rather than online deletes or incremental re-clustering.
