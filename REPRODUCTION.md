# Reproduction log

Upstream code: `sqyangit/FinMRAGBench`, commit `4a474ce`.
Corpus: `sqyang/FinMRAGBench-Corpus`, revision `8f5c8cf7b972ce271d259e45488a1d208d503cf9`.
Subset: five industries (AerospaceDefense, Apparel, Automobile, Restaurants, Bank); 540 questions,
323 filings, 39,652 pages (`data_bench_subset/`).

## Changes to upstream code

Defaults are kept: a command written for the upstream code behaves as before.

### Patch 1: five-industry subset
- `FinMRAGAgent/utils/industry.py` (new): industry-list parsing and exact ticker matching.
- `FinMRAGAgent/search_engine.py`: `industry` accepts a comma-separated list of industries.
- `FinMRAGAgent/search_engine_api.py`: `--industry` accepts the same list.
- `FinMRAGAgent/eval.py`: `--annotation_dir` and `--results_root`, so subset runs read
  `data_bench_subset/` and write to their own results folder.
- `FinMRAGAgent/scripts/render_pages.py` (new): resumable page rendering, 200 DPI, 1-based page names.
- `scripts/make_subset.py` (new): builds `data_bench_subset/`.

### Patch 2: setup A (text-only RAG)
- `FinMRAGAgent/scripts/extract_page_text.py` (new): fills `ppocr/` with the PDF text layer
  (`pdftotext -layout`, one file per page, runs of spaces shrunk to two). Stands in for the
  paper's OCR step, which is not released.
- `FinMRAGAgent/ingestion.py`: command-line options; without options it runs the original
  ColQwen2 image ingestion. A page with no text writes an empty `.node` file instead of
  embedding an empty string (upstream's node loader already drops empty text nodes).
- `FinMRAGAgent/search_engine_api.py`: `--embed_model`, `--node_dir_prefix` (or `FINMRAG_NODE_DIR`)
  and `--host`. Defaults unchanged (ColQwen2, folder chosen from the model name, 0.0.0.0).
- `FinMRAGAgent/eval.py`: experiments `text_rag` (BGE-M3 search over page text, top 10 distinct
  pages) and `text_gold_rag` (annotated evidence pages as text). Both use the vanilla task prompts
  plus one sentence saying the evidence is page text, and the same client as `vanilla_rag`
  (temperature 0, max_tokens 2048). New options `--max_samples` and `--text_dir_prefix`.
- Tests: `tests/test_subset.py`, `tests/test_setup_a.py` (no GPU or network).
- The tests need `reportlab` from `requirements-test.txt`; without it 6 PDF tests are skipped.

## Runs

One line per reported run.

| Date | Commit or tag | Setup | Command | Models | vLLM | Hardware | Notes |
|---|---|---|---|---|---|---|---|
