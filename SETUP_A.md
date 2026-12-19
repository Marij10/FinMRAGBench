# Setup A: text-only RAG, run order

Text search (BGE-M3 over the PDF text of each page) → top 10 pages → Qwen3-VL-8B answers from
the page text, with the same task prompts as `vanilla_rag`. Run on the GPU instance, from
`FinMRAGAgent/`, in `~/envs/finmrag` unless a step says otherwise. Long steps go in `tmux`,
with logs in `/data/logs`.

Before any step, and especially inside each `tmux` session, run:

```bash
export HF_HOME=/data/hf-cache LLAMA_INDEX_CACHE_DIR=/data/llama-index-cache
```

llama_index's `HuggingFaceEmbedding` (A2, A3) ignores `HF_HOME`; without the second variable it
downloads BGE-M3 to `/tmp/llama_index` on the root disk.

Prerequisites: `data/FinanceReport -> /data/FinanceReport` holds `pdf/`;
`data_bench_subset/filings.txt` exists (made by `scripts/make_subset.py --manifest ...`);
`sudo apt-get install -y poppler-utils` (gives `pdftotext` and `pdfinfo`).

## A1. Page text (CPU, minutes)

```bash
mkdir -p /data/logs
python scripts/extract_page_text.py --filings ../data_bench_subset/filings.txt --workers 8 \
  2>&1 | tee /data/logs/a1_extract.log
```

Expect `39652 pages in page_text_stats.csv`. The last line also says how many pages have no
text layer. Open two or three table pages in `data/FinanceReport/ppocr/` next to their images
and check that a row's numbers sit on one line.

## A2. Embed the page text with BGE-M3 (GPU, before vLLM starts)

```bash
python ingestion.py --input_prefix ppocr --output_prefix bge_ingestion_pdftext \
  --embed_model_name BAAI/bge-m3 2>&1 | tee /data/logs/a2_ingest.log
ls data/FinanceReport/bge_ingestion_pdftext | wc -l      # expect 39652
```

Resumable: existing `.node` files are skipped.

## A3. Text search service (terminal 1; start it before vLLM)

```bash
python search_engine_api.py --embed_model BAAI/bge-m3 --node_dir_prefix bge_ingestion_pdftext \
  --industry AerospaceDefense,Apparel,Automobile,Restaurants,Bank --port 8112 --host 127.0.0.1
```

Check from another terminal:

```bash
curl -s -X POST localhost:8112/search -H 'Content-Type: application/json' \
  -d '{"query": "Boeing total revenues 2023"}' \
  | python -c "import json,sys; print([n['node']['metadata']['filename'] for n in json.load(sys.stdin)['source_nodes']])"
```

## A4. Answer model (terminal 2, `~/envs/vllm`)

```bash
vllm serve Qwen/Qwen3-VL-8B-Instruct --host 127.0.0.1 --port 8001 \
  --max-model-len 65536 --gpu-memory-utilization 0.8 \
  --served-model-name Qwen/Qwen3-VL-8B-Instruct
```

0.8 leaves room for the BGE-M3 query model (setup A only; the ColQwen2 search of setups B–D
needs a lower value).

## A5. Smoke run, then the full run (terminal 3)

```bash
TASKS="explainable_fact_verification numerical_reasoning table_generation chart_generation knowledge_reasoning"
COMMON="--dataset FinanceReport --annotation_dir ../data_bench_subset \
  --generate_vlm Qwen/Qwen3-VL-8B-Instruct --generate_port 8001 --search_port 8112 --workers_num 4"

# smoke: 20 questions per task, in a separate results folder
for t in $TASKS; do python eval.py --experiment_type text_rag --query_file $t.json $COMMON \
  --results_root ../results_smoke --max_samples 20; done 2>&1 | tee /data/logs/a5_smoke.log

# full: all 540 questions
for t in $TASKS; do python eval.py --experiment_type text_rag --query_file $t.json $COMMON \
  --results_root ../results_subset; done 2>&1 | tee /data/logs/a5_full.log
```

Output per task: `results_subset/text_rag/Qwen3-VL-8B-Instruct/text_rag_Qwen3-VL-8B-Instruct_<task>.jsonl`
and `..._eval.json` (Recall@1/5/10 and the other retrieval metrics). `<task>` is the query file's
name, except that `explainable_fact_verification` writes `..._fact_verify.jsonl` and
`..._fact_verify_eval.json`. Each record also has
`recall_pages`, `context_chars` and `empty_pages`. Failed questions are kept with
`status: error`; rerunning the same command retries only the missing ones.

Optional reference (proposed, not yet approved): `--experiment_type text_gold_rag` gives the
annotated evidence pages as text, which separates retrieval errors from the effect of text
versus images (compare with `gold_rag`).

Numerical scoring (token F1 / EM), from `evaluation/`:

```bash
python -c "import eval_numerical as e; from metrics.qa_metrics import QAMetric; e.qa_metric = QAMetric(); \
e.evaluate_all_with_average2('../results_subset/text_rag/Qwen3-VL-8B-Instruct/text_rag_Qwen3-VL-8B-Instruct_numerical_reasoning.jsonl')"
```

The other task scorers have their paths set inside their main blocks; fact verification and
knowledge reasoning need the judge model.

After the run: log the commit tag, model versions, vLLM version and the commands in
`REPRODUCTION.md`, then `aws s3 sync` results and logs and download them to your laptop.
