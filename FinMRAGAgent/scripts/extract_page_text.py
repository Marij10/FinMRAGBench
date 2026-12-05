"""Extract the text layer of corpus PDF pages, one text file per page (setup A).

The paper's text pipeline reads OCR output from data/FinanceReport/ppocr, but the
OCR step is not released. This script fills the same folder from the text that
is already embedded in the PDFs, using poppler's ``pdftotext -layout`` so that
the cells of a table row stay on one line.

Output names follow the image convention with a .txt suffix:
<TICKER>_10K_<YEAR>_<PAGE>.txt, 1-based page numbers.

Whitespace: ``-layout`` pads columns with long runs of spaces. By default each
run of two or more spaces is shrunk to exactly two spaces (the column gap stays
visible, the token count drops) and runs of blank lines are shrunk to one blank
line. Use --keep-spacing to write the raw pdftotext output instead.

Usage (from FinMRAGAgent/):
    python scripts/extract_page_text.py --filings ../data_bench_subset/filings.txt
    python scripts/extract_page_text.py --pages ../data_bench_subset/gold_pages_outside_subset.txt

Existing complete filings are skipped, so an interrupted run can be restarted.
At the end, a CSV with the number of non-space characters per page is written
next to the output folder (page_text_stats.csv), and pages with almost no text
(likely image-only pages) are counted.
Requires poppler-utils (pdftotext, pdfinfo).
"""
import argparse
import csv
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PAGE_PATTERN = re.compile(r"^(?P<stem>.+?_10K_\d{4})_(?P<page>\d+)\.(?:jpg|txt)$")
LOW_TEXT_CHARS = 50        # pages with fewer non-space characters are reported
_SPACE_RUN = re.compile(r" {2,}")
_BLANK_RUN = re.compile(r"\n{3,}")


def read_list(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


def text_name(stem, page):
    return f"{stem}_{page}.txt"


def normalise(text):
    """Shrink layout padding; keep line structure."""
    lines = [_SPACE_RUN.sub("  ", line).rstrip() for line in text.split("\n")]
    return _BLANK_RUN.sub("\n\n", "\n".join(lines)).strip("\n") + "\n"


def page_count(pdf_path):
    out = subprocess.run(["pdfinfo", str(pdf_path)], capture_output=True, text=True, check=True).stdout
    match = re.search(r"^Pages:\s+(\d+)", out, re.MULTILINE)
    if not match:
        raise ValueError(f"{Path(pdf_path).name}: pdfinfo reported no page count")
    return int(match.group(1))


def pdf_text(pdf_path, first=None, last=None):
    """Return the text of pages first..last (1-based, inclusive) as a list of strings."""
    cmd = ["pdftotext", "-layout", "-enc", "UTF-8"]
    if first is not None:
        cmd += ["-f", str(first), "-l", str(last)]
    cmd += [str(pdf_path), "-"]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout.decode("utf-8", errors="replace")
    pages = out.split("\f")
    # pdftotext ends every page with a form feed, so the last element is empty.
    if pages and pages[-1].strip() == "":
        pages = pages[:-1]
    return pages


def write_pages(stem, first, pages, text_dir, keep_spacing):
    for offset, text in enumerate(pages):
        content = text if keep_spacing else normalise(text)
        (Path(text_dir) / text_name(stem, first + offset)).write_text(content, encoding="utf-8")
    return len(pages)


def extract_filing(pdf_path, text_dir, keep_spacing=False):
    """Write every page of one filing unless all are present. Returns (name, written, error)."""
    try:
        stem = Path(pdf_path).stem
        n_pages = page_count(pdf_path)
        if all((Path(text_dir) / text_name(stem, p)).exists() for p in range(1, n_pages + 1)):
            return Path(pdf_path).name, 0, None
        pages = pdf_text(pdf_path)
        if len(pages) != n_pages:
            raise ValueError(f"pdfinfo reports {n_pages} pages, pdftotext returned {len(pages)}")
        return Path(pdf_path).name, write_pages(stem, 1, pages, text_dir, keep_spacing), None
    except Exception as exc:  # report and continue with other filings
        return Path(pdf_path).name, 0, f"{type(exc).__name__}: {exc}"


def extract_page(pdf_dir, text_dir, page_name, keep_spacing=False):
    """Write one page given as <TICKER>_10K_<YEAR>_<PAGE>.jpg or .txt. Returns (name, written, error)."""
    match = PAGE_PATTERN.match(page_name)
    if not match:
        return page_name, 0, "unexpected page name"
    stem, page = match["stem"], int(match["page"])
    if (Path(text_dir) / text_name(stem, page)).exists():
        return page_name, 0, None
    try:
        pages = pdf_text(Path(pdf_dir) / f"{stem}.pdf", page, page)
        if len(pages) != 1:
            raise ValueError(f"expected 1 page, pdftotext returned {len(pages)}")
        return page_name, write_pages(stem, page, pages, text_dir, keep_spacing), None
    except Exception as exc:
        return page_name, 0, f"{type(exc).__name__}: {exc}"


def write_stats(text_dir, out_csv, stems=None, page_names=None):
    """Write name, filing, page, non-space characters for the selected pages; return rows."""
    rows = []
    wanted = set(stems or [])
    singles = {text_name(*PAGE_PATTERN.match(n).group("stem", "page")) for n in (page_names or [])
               if PAGE_PATTERN.match(n)}
    for name in sorted(os.listdir(text_dir)):
        match = PAGE_PATTERN.match(name)
        if not match or (match["stem"] not in wanted and name not in singles):
            continue
        text = (Path(text_dir) / name).read_text(encoding="utf-8")
        rows.append((name, match["stem"], int(match["page"]), len(re.sub(r"\s", "", text))))
    rows.sort(key=lambda r: (r[1], r[2]))
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["page_file", "filing", "page", "non_space_chars"])
        writer.writerows(rows)
    return rows


def main(argv=None):
    here = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdf-dir", default=str(here / "data" / "FinanceReport" / "pdf"))
    parser.add_argument("--text-dir", default=str(here / "data" / "FinanceReport" / "ppocr"))
    parser.add_argument("--filings", help="Text file listing PDF names to extract in full")
    parser.add_argument("--pages", help="Text file listing single pages (.jpg or .txt names)")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--keep-spacing", action="store_true", help="Write raw pdftotext -layout output")
    args = parser.parse_args(argv)
    if not args.filings and not args.pages:
        parser.error("give --filings and/or --pages")

    Path(args.text_dir).mkdir(parents=True, exist_ok=True)
    filings = read_list(args.filings) if args.filings else []
    singles = read_list(args.pages) if args.pages else []
    jobs = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for name in filings:
            jobs.append(pool.submit(extract_filing, Path(args.pdf_dir) / name, args.text_dir, args.keep_spacing))
        for name in singles:
            jobs.append(pool.submit(extract_page, args.pdf_dir, args.text_dir, name, args.keep_spacing))
        written, failures = 0, []
        for done, job in enumerate(as_completed(jobs), 1):
            name, count, error = job.result()
            written += count
            if error:
                failures.append(f"{name}\t{error}")
            if done % 25 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} jobs, {written} pages written, {len(failures)} failures", flush=True)

    stats_csv = Path(args.text_dir).parent / "page_text_stats.csv"
    rows = write_stats(args.text_dir, stats_csv, [Path(n).stem for n in filings], singles)
    empty = sum(1 for r in rows if r[3] == 0)
    low = sum(1 for r in rows if r[3] < LOW_TEXT_CHARS)
    print(f"{len(rows)} pages in {stats_csv.name}: {empty} have no text layer, {low} have fewer than "
          f"{LOW_TEXT_CHARS} non-space characters (image-only or near-empty pages)")
    if failures:
        log = Path(args.text_dir).parent / "text_failures.tsv"
        log.write_text("\n".join(failures) + "\n", encoding="utf-8")
        print(f"Failures logged to {log}")
        sys.exit(1)


if __name__ == "__main__":
    main()
