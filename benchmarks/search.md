# Search model comparison

The test sends eight English and Russian queries to the worker's /search endpoint, each with four fixed candidates and one relevant note. The answer model is the same in both runs. Timing includes ranking and answering with loaded models. It excludes query embedding, database retrieval and network transit.

| Mode | Relevant first | Mean reciprocal rank | Median | Slowest | Fallbacks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Input order | 2/8 | 0.552 | — | — | — |
| Shared 4B | 8/8 | 1.000 | 3.31 s | 4.45 s | 0/8 |
| Separate 0.6B ranker and 4B answer | 4/8 | 0.750 | 3.00 s | 3.93 s | 0/8 |

The smaller ranker saved 0.31 seconds at the median but missed first place on four queries. Keep the shared default for this workload. One small synthetic run cannot predict performance on a personal collection or at the 12-candidate limit. The benchmark scores order only. It does not grade answer quality.

## Reproduction

Run `python -m benchmarks.search` with the local-model extra on an Apple M5, four CPU threads, 4096 context, zero GPU layers, seed 42, llama-cpp-python 0.3.37. The script prints HTTP status, relevant rank and seconds for each case. An unavailable worker or a response at or beyond 30 seconds counts as a fallback to input order.

- MODEL_PATH uses unsloth/Qwen3-4B-Instruct-2507-GGUF revision `a06e946bb6b655725eafa393f4a9745d460374c9`, Q4_K_M.
- SEARCH_RERANKER_MODEL_PATH uses Qwen/Qwen3-0.6B-GGUF revision `23749fefcc72300e3a2ad315e1317431b06b590a`, Q8_0.
