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
  ColQwen2 image ingestion. A page with no text writes a `.node` file containing an empty list
  (`[]`) instead of embedding an empty string (upstream's node loader already drops empty text nodes).
- `FinMRAGAgent/search_engine_api.py`: `--embed_model`, `--node_dir_prefix` (or `FINMRAG_NODE_DIR`)
  and `--host`. Defaults unchanged (ColQwen2, folder chosen from the model name, 0.0.0.0).
- `FinMRAGAgent/eval.py`: experiments `text_rag` (BGE-M3 search over page text, top 10 distinct
  pages) and `text_gold_rag` (annotated evidence pages as text). Both use the vanilla task prompts
  plus one sentence saying the evidence is page text, and the same client as `vanilla_rag`
  (temperature 0, max_tokens 2048). New options `--max_samples` and `--text_dir_prefix`.
- Tests: `tests/test_subset.py`, `tests/test_setup_a.py` (no GPU or network).
- The tests need `reportlab` from `requirements-test.txt`; without it 6 PDF tests are skipped.
- `tests/test_env_imports.py` imports the real embedding stack (llama_index HuggingFace
  embeddings, sentence_transformers, colpali_engine, FlagEmbedding), each in its own process;
  packages that are not installed are skipped.

### Environment fixes (`requirements-lock-py311.txt`)
- `pyarrow==20.0.0` (was 26.0.1): `datasets==2.14.4` uses `pa.PyExtensionType`, removed in Arrow 21.0.0,
  so any import of sentence_transformers failed.
- `torch==2.6.0`, `torchvision==0.21.0` (were 2.5.1, 0.20.1; brings `triton==3.2.0` and
  `nvidia-cusparselt-cu12==0.6.2`): `transformers==4.57.1` refuses `torch.load` on torch < 2.6
  (CVE-2025-32434), and `BAAI/bge-m3` at `main` has only `pytorch_model.bin`.
- `export LLAMA_INDEX_CACHE_DIR=/data/llama-index-cache` (in `~/.bashrc` and every run command):
  llama_index's `HuggingFaceEmbedding` ignores `HF_HOME` and otherwise downloads BGE-M3 to `/tmp/llama_index`.

## Runs

One line per reported run.

| Date | Commit or tag | Setup | Command | Models | vLLM | Hardware | Notes |
|---|---|---|---|---|---|---|---|
| 2026-12-19 | `7e7502c` | A (`text_rag`) | `SETUP_A.md` A5 full loop: `eval.py --experiment_type text_rag`, 5 tasks, `--workers_num 4 --results_root ../results_subset` (vLLM command below) | `Qwen/Qwen3-VL-8B-Instruct` @`0c351dd`; `BAAI/bge-m3` @`5617a9f` (`pytorch_model.bin`) | 0.35.0 | g6e.2xlarge: 1× L40S 46 GB, 8 vCPU, 61 GiB RAM | 540/540, 0 errors, 33m29s. R@10 / Hit@10: FV .406 / .647, NR .424 / .641, TG .547 / .811, CG .534 / .705, KR .341 / .588; all 540 questions .457 / .681. No scoring yet. |

Run of 2026-12-19, details:
- Answer model (`~/envs/vllm`, with `HF_HOME=/data/hf-cache`):
  `vllm serve Qwen/Qwen3-VL-8B-Instruct --host 127.0.0.1 --port 8001 --max-model-len 65536 --gpu-memory-utilization 0.8 --served-model-name Qwen/Qwen3-VL-8B-Instruct`
- Search service (`~/envs/finmrag`): `python search_engine_api.py --embed_model BAAI/bge-m3 --node_dir_prefix bge_ingestion_pdftext --industry AerospaceDefense,Apparel,Automobile,Restaurants,Bank --port 8112 --host 127.0.0.1`
  (39,638 nodes: 39,652 pages less the 14 without text).
- `~/envs/finmrag`: `requirements-lock-py311.txt` + `requirements-test.txt`; torch 2.6.0+cu124, transformers 4.57.1.
- The all-question averages are means over the 540 per-question records; per task they equal the `_eval.json` values.
