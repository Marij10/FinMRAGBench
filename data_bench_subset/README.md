# Five-industry subset of FinMRAGBench

Selected 2026-12-04 on page and question counts only, before any model was run:
AerospaceDefense, Apparel, Automobile, Restaurants and Bank.

| Task | Kept | Total |
| --- | ---: | ---: |
| Explainable fact verification | 85 | 155 |
| Numerical reasoning | 142 | 213 |
| Table generation | 106 | 183 |
| Chart generation | 122 | 182 |
| Knowledge reasoning | 85 | 154 |
| **Total** | **540** | **887** |

A question is kept when all its gold evidence pages come from filings of these
industries. Items are copied unchanged, with their original ids. The corpus
subset is 323 of 723 filings and 39,649 of 96,549 pages (from the corpus
manifest; `filings.txt` is written when the manifest is passed).

## Rebuild

```bash
# the corpus download in the main README fetches pdf/* only; get the manifest too
hf download sqyang/FinMRAGBench-Corpus --repo-type dataset \
    --revision 8f5c8cf7b972ce271d259e45488a1d208d503cf9 \
    --include "manifest.jsonl" --local-dir FinMRAGAgent/data/FinanceReport
python scripts/make_subset.py --manifest FinMRAGAgent/data/FinanceReport/manifest.jsonl
```

With the manifest, the script also checks that every gold page exists in the
corpus and prints the filing and page totals (expected: 323 filings, 39,649 pages).

## Use

```bash
cd FinMRAGAgent
# render only what is needed
python scripts/render_pages.py --filings ../data_bench_subset/filings.txt
python scripts/render_pages.py --pages ../data_bench_subset/gold_pages_outside_subset.txt
# index and serve only the subset industries
python search_engine_api.py --industry AerospaceDefense,Apparel,Automobile,Restaurants,Bank
# run on the subset, writing results apart from full runs
python eval.py --annotation_dir ../data_bench_subset --results_root ../results_subset \
    --experiment_type vanilla_rag --query_file numerical_reasoning.json
```

Gold-evidence RAG needs only the gold pages, so run it on the full benchmark
(default `--annotation_dir`) for a direct comparison with the paper's Table 6;
its subset scores are a filter of those results.

Retrieval and vanilla-RAG scores on this subset face fewer distractor pages
than the paper's full-corpus setting and are not directly comparable with it.
