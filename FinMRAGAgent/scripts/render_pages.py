"""Render corpus PDF pages to JPEG images for indexing and gold-evidence runs.

Replaces the commented-out rendering block in pdf2images.py with a resumable,
selectable version. Output names follow the benchmark convention
<TICKER>_10K_<YEAR>_<PAGE>.jpg (1-based page), as in the original code.

Usage (from FinMRAGAgent/):
    # whole filings of the subset
    python scripts/render_pages.py --filings ../data_bench_subset/filings.txt
    # single gold pages from the excluded industries (for gold_rag on all 887)
    python scripts/render_pages.py --pages ../data_bench_subset/gold_pages_outside_subset.txt

Existing images are skipped, so an interrupted run can simply be restarted.
Requires poppler (pdftoppm) and pdf2image.
"""
import argparse
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from pdf2image import convert_from_path, pdfinfo_from_path

DEFAULT_DPI = 200          # pdf2image's default; the paper does not state its DPI
CHUNK_PAGES = 16           # pages converted per call, to bound memory
PAGE_PATTERN = re.compile(r"^(?P<stem>.+?_10K_\d{4})_(?P<page>\d+)\.jpg$")


def read_list(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


def image_name(stem, page):
    return f"{stem}_{page}.jpg"


def render_range(pdf_path, img_dir, first, last, dpi):
    """Render pages first..last (1-based, inclusive); return number written."""
    stem = Path(pdf_path).stem
    images = convert_from_path(str(pdf_path), dpi=dpi, first_page=first, last_page=last, thread_count=1)
    if len(images) != last - first + 1:
        raise ValueError(f"{Path(pdf_path).name}: expected pages {first}-{last}, got {len(images)} images")
    for offset, image in enumerate(images):
        image.convert("RGB").save(Path(img_dir) / image_name(stem, first + offset), "JPEG")
    return len(images)


def render_filing(pdf_path, img_dir, dpi):
    """Render every missing page of one filing. Returns (pdf name, pages written, error)."""
    try:
        stem = Path(pdf_path).stem
        n_pages = int(pdfinfo_from_path(str(pdf_path))["Pages"])
        missing = [p for p in range(1, n_pages + 1) if not (Path(img_dir) / image_name(stem, p)).exists()]
        written = 0
        # group consecutive missing pages into chunks
        start = None
        for i, page in enumerate(missing):
            if start is None:
                start = prev = page
            elif page != prev + 1 or page - start >= CHUNK_PAGES:
                written += render_range(pdf_path, img_dir, start, prev, dpi)
                start = page
            prev = page
            if i == len(missing) - 1:
                written += render_range(pdf_path, img_dir, start, prev, dpi)
        return Path(pdf_path).name, written, None
    except Exception as exc:  # report and continue with other filings
        return Path(pdf_path).name, 0, f"{type(exc).__name__}: {exc}"


def render_page(pdf_dir, img_dir, page_name, dpi):
    """Render one page given as <TICKER>_10K_<YEAR>_<PAGE>.jpg. Returns (name, written, error)."""
    match = PAGE_PATTERN.match(page_name)
    if not match:
        return page_name, 0, "unexpected page name"
    if (Path(img_dir) / page_name).exists():
        return page_name, 0, None
    pdf_path = Path(pdf_dir) / f"{match['stem']}.pdf"
    try:
        page = int(match["page"])
        return page_name, render_range(pdf_path, img_dir, page, page, dpi), None
    except Exception as exc:
        return page_name, 0, f"{type(exc).__name__}: {exc}"


def main(argv=None):
    here = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdf-dir", default=str(here / "data" / "FinanceReport" / "pdf"))
    parser.add_argument("--img-dir", default=str(here / "data" / "FinanceReport" / "img"))
    parser.add_argument("--filings", help="Text file listing PDF names to render in full")
    parser.add_argument("--pages", help="Text file listing single page images to render")
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args(argv)
    if not args.filings and not args.pages:
        parser.error("give --filings and/or --pages")

    Path(args.img_dir).mkdir(parents=True, exist_ok=True)
    jobs = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.filings:
            for name in read_list(args.filings):
                jobs.append(pool.submit(render_filing, Path(args.pdf_dir) / name, args.img_dir, args.dpi))
        if args.pages:
            for name in read_list(args.pages):
                jobs.append(pool.submit(render_page, args.pdf_dir, args.img_dir, name, args.dpi))
        written, failures = 0, []
        for done, job in enumerate(as_completed(jobs), 1):
            name, count, error = job.result()
            written += count
            if error:
                failures.append(f"{name}\t{error}")
            if done % 25 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} jobs, {written} pages written, {len(failures)} failures", flush=True)
    if failures:
        log = Path(args.img_dir).parent / "render_failures.tsv"
        log.write_text("\n".join(failures) + "\n", encoding="utf-8")
        print(f"Failures logged to {log}")
        sys.exit(1)


if __name__ == "__main__":
    main()
