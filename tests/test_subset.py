"""Tests for the industry subset tooling (no GPU, models or network needed)."""
import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "FinMRAGAgent"))
from utils.industry import (filter_by_tickers, load_industry_map,  # noqa: E402
                            parse_industries, ticker_of, tickers_for)


def load_script(relative_path, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STOCK_MAP = ROOT / "auto_synthesis" / "stock_map.py"
FIVE = "AerospaceDefense,Apparel,Automobile,Restaurants,Bank"


class IndustryHelpers(unittest.TestCase):
    def setUp(self):
        self.industry_map = load_industry_map(STOCK_MAP)

    def test_map_has_ten_industries(self):
        self.assertEqual(len(self.industry_map), 10)
        self.assertIn("Bank", self.industry_map)

    def test_parse_industries(self):
        self.assertIsNone(parse_industries(None))
        self.assertIsNone(parse_industries("None"))
        self.assertEqual(parse_industries("Bank"), ["Bank"])
        self.assertEqual(parse_industries(" Bank, Apparel ,Bank"), ["Bank", "Apparel"])
        self.assertEqual(parse_industries(["Bank", "Apparel"], self.industry_map), ["Bank", "Apparel"])
        with self.assertRaises(ValueError):
            parse_industries("Banks", self.industry_map)

    def test_ticker_matching_is_exact(self):
        self.assertEqual(ticker_of("BAC_10K_2023_12.node"), "BAC")
        self.assertEqual(ticker_of("C_10K_2021.pdf"), "C")
        files = ["BA_10K_2023_1.node", "BAC_10K_2023_1.node", "C_10K_2021_3.node", "readme.txt"]
        self.assertEqual(filter_by_tickers(files, {"BA"}), ["BA_10K_2023_1.node"])
        self.assertEqual(filter_by_tickers(files, {"BAC", "C"}), ["BAC_10K_2023_1.node", "C_10K_2021_3.node"])

    def test_five_industries_have_disjoint_tickers(self):
        tickers = tickers_for(parse_industries(FIVE), self.industry_map)
        self.assertEqual(len(tickers), sum(len(self.industry_map[i]) for i in parse_industries(FIVE)))


class MakeSubset(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.module = load_script("scripts/make_subset.py", "make_subset")

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_default_selection_counts(self):
        info = self.module.build_subset(FIVE, ROOT / "data_bench", self.tmp, STOCK_MAP)
        kept = {name: task["kept"] for name, task in info["tasks"].items()}
        self.assertEqual(kept, {
            "explainable_fact_verification.json": 85,
            "numerical_reasoning.json": 142,
            "table_generation.json": 106,
            "chart_generation.json": 122,
            "knowledge_reasoning.json": 85,
        })
        self.assertEqual(info["questions_kept"], 540)
        self.assertEqual(info["questions_total"], 887)
        self.assertEqual(info["gold_pages_all"], 1357)

    def test_output_keeps_original_items_unchanged(self):
        self.module.build_subset(FIVE, ROOT / "data_bench", self.tmp, STOCK_MAP)
        tickers = tickers_for(parse_industries(FIVE), load_industry_map(STOCK_MAP))
        for task_file in self.module.TASK_FILES:
            original = {i["id"]: i for i in json.loads((ROOT / "data_bench" / task_file).read_text())["result"]}
            subset = json.loads((self.tmp / task_file).read_text())["result"]
            for item in subset:
                self.assertEqual(item, original[item["id"]])
                self.assertTrue(all(page.split("_10K_")[0] in tickers for page in item["evidence_pages"]))

    def test_manifest_filings_and_gold_page_checks(self):
        manifest = self.tmp / "manifest.jsonl"
        # A tiny fake corpus: every gold filing with enough pages, plus one extra filing per side.
        pages_needed = {}
        for task_file in self.module.TASK_FILES:
            for item in json.loads((ROOT / "data_bench" / task_file).read_text())["result"]:
                for page in item["evidence_pages"]:
                    ticker, year, number = self.module.parse_page(page)
                    key = f"{ticker}_10K_{year}.pdf"
                    pages_needed[key] = max(pages_needed.get(key, 0), number)
        pages_needed["MCD_10K_2017.pdf"] = 50     # restaurants -> in subset
        pages_needed["NVDA_10K_2017.pdf"] = 50    # semiconductors -> outside
        with open(manifest, "w") as handle:
            for name, pages in pages_needed.items():
                handle.write(json.dumps({"path": f"pdf/{name}", "filename": name,
                                         "ticker": name.split("_10K_")[0], "pages": pages}) + "\n")
        out = self.tmp / "out"
        info = self.module.build_subset(FIVE, ROOT / "data_bench", out, STOCK_MAP, manifest)
        filings = (out / "filings.txt").read_text().split()
        self.assertIn("MCD_10K_2017.pdf", filings)
        self.assertNotIn("NVDA_10K_2017.pdf", filings)
        self.assertEqual(info["filings_kept"], len(filings))
        # Gold pages outside the subset are exactly those of excluded tickers.
        outside = (out / "gold_pages_outside_subset.txt").read_text().split()
        tickers = set(info["tickers"])
        self.assertTrue(outside and all(p.split("_10K_")[0] not in tickers for p in outside))

        # A manifest that is missing a gold filing must be rejected.
        lines = manifest.read_text().splitlines()
        manifest.write_text("\n".join(l for l in lines if '"MCD_10K_2023.pdf"' not in l) + "\n")
        with self.assertRaises(ValueError):
            self.module.build_subset(FIVE, ROOT / "data_bench", self.tmp / "bad", STOCK_MAP, manifest)


class SearchEngineIndustryFilter(unittest.TestCase):
    """load_nodes() with heavy dependencies stubbed out; checks which .node files it reads."""

    def load_search_engine(self):
        from types import ModuleType
        from unittest.mock import MagicMock, patch

        def stub(name, **attrs):
            module = ModuleType(name)
            module.__dict__.update(attrs)
            return module

        names = ["Settings", "RetrieverQueryEngine", "QueryBundle", "NodeWithScore", "BaseNode",
                 "MetadataMode", "IndexNode", "ImageNode", "TextNode", "VectorStoreIndex",
                 "StorageContext", "HuggingFaceEmbedding", "VL_Embedding", "GaussianMixture"]
        m = {n: MagicMock(name=n) for n in names}
        stubs = {
            "torch": stub("torch"),
            "sklearn": stub("sklearn"),
            "sklearn.mixture": stub("sklearn.mixture", GaussianMixture=m["GaussianMixture"]),
            "llama_index": stub("llama_index"),
            "llama_index.core": stub("llama_index.core", Settings=m["Settings"],
                                     VectorStoreIndex=m["VectorStoreIndex"], StorageContext=m["StorageContext"]),
            "llama_index.core.query_engine": stub("llama_index.core.query_engine",
                                                  RetrieverQueryEngine=m["RetrieverQueryEngine"]),
            "llama_index.core.indices": stub("llama_index.core.indices"),
            "llama_index.core.indices.query": stub("llama_index.core.indices.query"),
            "llama_index.core.indices.query.schema": stub("llama_index.core.indices.query.schema",
                                                          QueryBundle=m["QueryBundle"]),
            "llama_index.core.schema": stub("llama_index.core.schema", **{n: m[n] for n in (
                "NodeWithScore", "BaseNode", "MetadataMode", "IndexNode", "ImageNode", "TextNode")}),
            "llama_index.embeddings": stub("llama_index.embeddings"),
            "llama_index.embeddings.huggingface": stub("llama_index.embeddings.huggingface",
                                                       HuggingFaceEmbedding=m["HuggingFaceEmbedding"]),
            "llms": stub("llms"),
            "llms.vl_embedding": stub("llms.vl_embedding", VL_Embedding=m["VL_Embedding"]),
            # each .node file "contains" one node: its own name
            "utils.format_converter": stub("utils.format_converter",
                                           nodefile2node=lambda path: [Path(path).name], nodes2dict=MagicMock()),
        }
        spec = importlib.util.spec_from_file_location("_test_search_engine", ROOT / "FinMRAGAgent" / "search_engine.py")
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, stubs):
            spec.loader.exec_module(module)
        return module

    def test_load_nodes_filters_by_industry_list(self):
        module = self.load_search_engine()
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        for name in ["BAC_10K_2023_1.node", "BA_10K_2023_1.node", "MCD_10K_2023_38.node",
                     "NVDA_10K_2024_5.node", "notes.txt"]:
            (tmp / name).write_text("{}")
        engine = object.__new__(module.SearchEngine)
        engine.node_dir = str(tmp)
        with unittest.mock.patch("builtins.print"):
            self.assertEqual(sorted(engine.load_nodes("Bank")), ["BAC_10K_2023_1.node"])
            self.assertEqual(sorted(engine.load_nodes("Bank,Restaurants,AerospaceDefense")),
                             ["BAC_10K_2023_1.node", "BA_10K_2023_1.node", "MCD_10K_2023_38.node"])
            self.assertEqual(len(engine.load_nodes(None)), 4)   # all .node files
            with self.assertRaises(ValueError):
                engine.load_nodes("Banks")


@unittest.skipUnless(shutil.which("pdftoppm") and importlib.util.find_spec("reportlab")
                     and importlib.util.find_spec("pdf2image"), "needs poppler, reportlab and pdf2image")
class RenderPages(unittest.TestCase):
    def setUp(self):
        from reportlab.pdfgen import canvas
        self.tmp = Path(tempfile.mkdtemp())
        self.pdf_dir, self.img_dir = self.tmp / "pdf", self.tmp / "img"
        self.pdf_dir.mkdir()
        c = canvas.Canvas(str(self.pdf_dir / "TST_10K_2023.pdf"))
        for page in range(1, 21):
            c.drawString(72, 720, f"page {page}")
            c.showPage()
        c.save()
        self.module = load_script("FinMRAGAgent/scripts/render_pages.py", "render_pages")

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_full_filing_is_resumable(self):
        self.img_dir.mkdir()
        name, written, error = self.module.render_filing(self.pdf_dir / "TST_10K_2023.pdf", self.img_dir, 50)
        self.assertIsNone(error)
        self.assertEqual(written, 20)
        self.assertEqual(sorted(p.name for p in self.img_dir.iterdir()),
                         sorted(f"TST_10K_2023_{i}.jpg" for i in range(1, 21)))
        (self.img_dir / "TST_10K_2023_7.jpg").unlink()
        (self.img_dir / "TST_10K_2023_19.jpg").unlink()
        _, written, _ = self.module.render_filing(self.pdf_dir / "TST_10K_2023.pdf", self.img_dir, 50)
        self.assertEqual(written, 2)

    def test_single_pages(self):
        self.img_dir.mkdir()
        _, written, error = self.module.render_page(self.pdf_dir, self.img_dir, "TST_10K_2023_5.jpg", 50)
        self.assertEqual((written, error), (1, None))
        self.assertTrue((self.img_dir / "TST_10K_2023_5.jpg").exists())
        _, written, _ = self.module.render_page(self.pdf_dir, self.img_dir, "TST_10K_2023_5.jpg", 50)
        self.assertEqual(written, 0)
        _, _, error = self.module.render_page(self.pdf_dir, self.img_dir, "TST_10K_2023_99.jpg", 50)
        self.assertIsNotNone(error)


if __name__ == "__main__":
    unittest.main()
