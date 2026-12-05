"""Build an industry subset of FinMRAGBench.

Keeps every question whose gold evidence comes only from filings of the chosen
industries, with original ids and fields unchanged, and writes the lists needed
to render and index only that part of the corpus.

Default selection (decided 2026-12-04): AerospaceDefense, Apparel, Automobile,
Restaurants, Bank -> 540 of 887 questions.

Usage (from the repository root):
    python scripts/make_subset.py --manifest path/to/manifest.jsonl

Outputs in --out (default: data_bench_subset/):
    <the five annotation files>        same format as data_bench/, subset only
    subset_info.json                   selection, counts, ids, source checksums
    filings.txt                        subset PDF file names (needs --manifest)
    gold_pages_all.txt                 all gold evidence pages (gold_rag on all 887)
    gold_pages_outside_subset.txt      gold pages from excluded industries
"""
import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "FinMRAGAgent"))
from utils.industry import load_industry_map, parse_industries, tickers_for, ticker_of  # noqa: E402

TASK_FILES = [
    "explainable_fact_verification.json",
    "numerical_reasoning.json",
    "table_generation.json",
    "chart_generation.json",
    "knowledge_reasoning.json",
]
DEFAULT_INDUSTRIES = "AerospaceDefense,Apparel,Automobile,Restaurants,Bank"
PAGE_PATTERN = re.compile(r"^(?P<ticker>.+?)_10K_(?P<year>\d{4})_(?P<page>\d+)\.jpg$")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_page(name):
    match = PAGE_PATTERN.match(name)
    if not match:
        raise ValueError(f"Unexpected evidence page name: {name}")
    return match["ticker"], int(match["year"]), int(match["page"])


def read_manifest(path):
    """Return {pdf file name: record} from the corpus manifest.jsonl."""
    records = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            filename = record.get("filename") or Path(record["path"]).name
            records[filename] = record
    return records


def build_subset(industries, annotation_dir, out_dir, stock_map, manifest=None):
    industry_map = load_industry_map(stock_map)
    industries = parse_industries(industries, industry_map)
    if not industries:
        raise ValueError("Choose at least one industry")
    keep_tickers = tickers_for(industries, industry_map)
    known_tickers = tickers_for(list(industry_map), industry_map)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    info = {
        "industries": industries,
        "tickers": sorted(keep_tickers),
        "source_annotations": {},
        "tasks": {},
    }
    all_gold_pages = set()
    excluded_cross_industry = 0

    for task_file in TASK_FILES:
        source = Path(annotation_dir) / task_file
        items = json.loads(source.read_text(encoding="utf-8"))["result"]
        kept = []
        for item in items:
            tickers = set()
            for page in item["evidence_pages"]:
                ticker, _, _ = parse_page(page)
                if ticker not in known_tickers:
                    raise ValueError(f"{task_file} id {item['id']}: ticker {ticker} not in stock_map")
                tickers.add(ticker)
                all_gold_pages.add(page)
            if tickers <= keep_tickers:
                kept.append(item)
            elif tickers & keep_tickers:
                excluded_cross_industry += 1
        with open(out_dir / task_file, "w", encoding="utf-8") as handle:
            json.dump({"result": kept}, handle, ensure_ascii=False, indent=2)
        info["source_annotations"][task_file] = sha256(source)
        info["tasks"][task_file] = {
            "kept": len(kept),
            "total": len(items),
            "ids": [item["id"] for item in kept],
        }

    outside = sorted(p for p in all_gold_pages if parse_page(p)[0] not in keep_tickers)
    (out_dir / "gold_pages_all.txt").write_text("\n".join(sorted(all_gold_pages)) + "\n", encoding="utf-8")
    (out_dir / "gold_pages_outside_subset.txt").write_text("\n".join(outside) + ("\n" if outside else ""), encoding="utf-8")
    info["questions_kept"] = sum(t["kept"] for t in info["tasks"].values())
    info["questions_total"] = sum(t["total"] for t in info["tasks"].values())
    info["questions_excluded_spanning_subset_and_other"] = excluded_cross_industry
    info["gold_pages_all"] = len(all_gold_pages)
    info["gold_pages_outside_subset"] = len(outside)

    if manifest:
        records = read_manifest(manifest)
        filings = sorted(f for f, r in records.items() if (r.get("ticker") or ticker_of(f)) in keep_tickers)
        (out_dir / "filings.txt").write_text("\n".join(filings) + "\n", encoding="utf-8")
        info["manifest"] = {"path": str(manifest), "sha256": sha256(manifest)}
        info["filings_kept"] = len(filings)
        info["filings_total"] = len(records)
        info["pages_kept"] = sum(int(records[f]["pages"]) for f in filings)
        info["pages_total"] = sum(int(r["pages"]) for r in records.values())
        # Every gold page must exist in the corpus.
        for page in all_gold_pages:
            ticker, year, number = parse_page(page)
            pdf = f"{ticker}_10K_{year}.pdf"
            if pdf not in records:
                raise ValueError(f"Gold page {page}: {pdf} missing from manifest")
            if number > int(records[pdf]["pages"]):
                raise ValueError(f"Gold page {page}: {pdf} has only {records[pdf]['pages']} pages")

    with open(out_dir / "subset_info.json", "w", encoding="utf-8") as handle:
        json.dump(info, handle, ensure_ascii=False, indent=2)
    return info


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--industries", default=DEFAULT_INDUSTRIES,
                        help=f"Comma-separated industry keys (default: {DEFAULT_INDUSTRIES})")
    parser.add_argument("--annotation-dir", default=str(ROOT / "data_bench"))
    parser.add_argument("--out", default=str(ROOT / "data_bench_subset"))
    parser.add_argument("--stock-map", default=str(ROOT / "auto_synthesis" / "stock_map.py"))
    parser.add_argument("--manifest", default=None, help="Corpus manifest.jsonl, for the filing list and page counts")
    args = parser.parse_args(argv)

    info = build_subset(args.industries, args.annotation_dir, args.out, args.stock_map, args.manifest)
    print(f"Industries: {', '.join(info['industries'])} ({len(info['tickers'])} tickers)")
    for task_file, task in info["tasks"].items():
        print(f"  {task_file:40s} {task['kept']:4d} / {task['total']}")
    print(f"  {'total':40s} {info['questions_kept']:4d} / {info['questions_total']}")
    if "filings_kept" in info:
        print(f"Filings: {info['filings_kept']} / {info['filings_total']}, "
              f"pages: {info['pages_kept']:,} / {info['pages_total']:,}")
    print(f"Gold pages: {info['gold_pages_all']} in total, {info['gold_pages_outside_subset']} outside the subset")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
