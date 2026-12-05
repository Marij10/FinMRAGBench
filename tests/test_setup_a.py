"""Tests for setup A (text-only RAG): page-text extraction, text ingestion options,
the search service options, and the text_rag / text_gold_rag experiments.

No GPU, model or network is used; heavy libraries are replaced by stubs.
Run with: python -m unittest discover -s tests
"""
import asyncio
import csv
import importlib.util
import io
import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, Mock, patch

ROOT = Path(__file__).resolve().parents[1]
AGENT = ROOT / "FinMRAGAgent"


def stub(name, **attrs):
    module = ModuleType(name)
    module.__dict__.update(attrs)
    return module


def load_module(relative_path, name, stubs=None, extra_path=None):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    path = [str(p) for p in (extra_path or [])] + sys.path
    with patch.dict(sys.modules, stubs or {}), patch.object(sys, "path", path):
        spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- A1: page text
@unittest.skipUnless(shutil.which("pdftotext") and shutil.which("pdfinfo")
                     and importlib.util.find_spec("reportlab"), "needs poppler-utils and reportlab")
class ExtractPageText(unittest.TestCase):
    def setUp(self):
        from reportlab.pdfgen import canvas
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.pdf_dir, self.text_dir = self.tmp / "pdf", self.tmp / "ppocr"
        self.pdf_dir.mkdir()
        self.text_dir.mkdir()
        self.pdf = self.pdf_dir / "TST_10K_2023.pdf"
        c = canvas.Canvas(str(self.pdf))
        c.drawString(72, 720, "Annual report cover")
        c.showPage()
        # page 2: a small table, header and one row, columns far apart
        for x, text in [(300, "2023"), (420, "2022")]:
            c.drawString(x, 700, text)
        for x, text in [(72, "Total revenue"), (300, "1,234"), (420, "1,100")]:
            c.drawString(x, 680, text)
        c.showPage()
        c.showPage()  # page 3: no text layer
        for page in (4, 5):
            c.drawString(72, 720, f"page {page}")
            c.showPage()
        c.save()
        self.m = load_module("FinMRAGAgent/scripts/extract_page_text.py", "extract_page_text")

    def page(self, n):
        return (self.text_dir / f"TST_10K_2023_{n}.txt").read_text(encoding="utf-8")

    def test_full_filing_one_based_and_resumable(self):
        name, written, error = self.m.extract_filing(self.pdf, self.text_dir)
        self.assertEqual((name, written, error), ("TST_10K_2023.pdf", 5, None))
        self.assertEqual(sorted(p.name for p in self.text_dir.iterdir()),
                         sorted(f"TST_10K_2023_{i}.txt" for i in range(1, 6)))
        self.assertIn("Annual report cover", self.page(1))
        self.assertIn("page 4", self.page(4))
        self.assertEqual(self.page(3).strip(), "")
        # the table row stays on one line, with the layout padding shrunk
        row = next(line for line in self.page(2).splitlines() if "Total revenue" in line)
        self.assertRegex(row, r"Total revenue\s+1,234\s+1,100")
        self.assertNotRegex(self.page(2), r" {3,}")
        # complete filings are skipped; a missing page triggers a re-run of the filing
        self.assertEqual(self.m.extract_filing(self.pdf, self.text_dir)[1], 0)
        (self.text_dir / "TST_10K_2023_4.txt").unlink()
        self.assertEqual(self.m.extract_filing(self.pdf, self.text_dir)[1], 5)

    def test_keep_spacing_writes_raw_layout(self):
        self.m.extract_filing(self.pdf, self.text_dir, keep_spacing=True)
        self.assertRegex(self.page(2), r"Total revenue {3,}1,234")

    def test_single_pages(self):
        _, written, error = self.m.extract_page(self.pdf_dir, self.text_dir, "TST_10K_2023_2.jpg")
        self.assertEqual((written, error), (1, None))
        self.assertIn("Total revenue", self.page(2))
        self.assertEqual(self.m.extract_page(self.pdf_dir, self.text_dir, "TST_10K_2023_2.txt")[1], 0)
        _, _, error = self.m.extract_page(self.pdf_dir, self.text_dir, "TST_10K_2023_99.jpg")
        self.assertIsNotNone(error)
        self.assertEqual(self.m.extract_page(self.pdf_dir, self.text_dir, "notes.jpg")[2], "unexpected page name")

    def test_main_writes_stats(self):
        filings = self.tmp / "filings.txt"
        filings.write_text("TST_10K_2023.pdf\n", encoding="utf-8")
        with redirect_stdout(io.StringIO()) as out:
            self.m.main(["--pdf-dir", str(self.pdf_dir), "--text-dir", str(self.text_dir),
                         "--filings", str(filings), "--workers", "2"])
        with open(self.tmp / "page_text_stats.csv", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([int(r["page"]) for r in rows], [1, 2, 3, 4, 5])
        self.assertEqual(rows[2]["non_space_chars"], "0")
        self.assertIn("5 pages in page_text_stats.csv: 1 have no text layer", out.getvalue())


# ------------------------------------------------------- A2: ingestion options
class IngestionOptions(unittest.TestCase):
    def setUp(self):
        names = ["IngestionPipeline", "SimpleFileNodeParser", "FlatReader", "HuggingFaceEmbedding",
                 "SentenceSplitter", "ImageNode", "SimpleDirectoryReader", "VL_Embedding"]
        m = {n: MagicMock(name=n) for n in names}
        stubs = {
            "tqdm": stub("tqdm", tqdm=lambda x, **k: x),
            "llama_index": stub("llama_index"),
            "llama_index.core": stub("llama_index.core", SimpleDirectoryReader=m["SimpleDirectoryReader"]),
            "llama_index.core.ingestion": stub("llama_index.core.ingestion", IngestionPipeline=m["IngestionPipeline"]),
            "llama_index.core.node_parser": stub("llama_index.core.node_parser",
                                                 SimpleFileNodeParser=m["SimpleFileNodeParser"],
                                                 SentenceSplitter=m["SentenceSplitter"]),
            "llama_index.readers": stub("llama_index.readers"),
            "llama_index.readers.file": stub("llama_index.readers.file", FlatReader=m["FlatReader"]),
            "llama_index.embeddings": stub("llama_index.embeddings"),
            "llama_index.embeddings.huggingface": stub("llama_index.embeddings.huggingface",
                                                       HuggingFaceEmbedding=m["HuggingFaceEmbedding"]),
            "llama_index.core.schema": stub("llama_index.core.schema", ImageNode=m["ImageNode"]),
            "llms": stub("llms"),
            "llms.vl_embedding": stub("llms.vl_embedding", VL_Embedding=m["VL_Embedding"]),
        }
        self.m = load_module("FinMRAGAgent/ingestion.py", "_test_ingestion", stubs)
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)

    def test_defaults_match_original_image_run(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("FINMRAG_EMBED_MODEL", None)
            args = self.m.arg_parse([])
        self.assertEqual((args.input_prefix, args.output_prefix, args.embed_model_name),
                         ("img", "colqwen_ingestion", "vidore/colqwen2-v1.0"))
        self.assertEqual(Path(args.dataset_dir), Path("data/FinanceReport"))
        args = self.m.arg_parse(["--input_prefix", "ppocr", "--output_prefix", "bge_ingestion_pdftext",
                                 "--embed_model_name", "BAAI/bge-m3"])
        self.assertEqual((args.input_prefix, args.output_prefix, args.embed_model_name),
                         ("ppocr", "bge_ingestion_pdftext", "BAAI/bge-m3"))

    def test_empty_page_text_gives_empty_node_file(self):
        ing = object.__new__(self.m.Ingestion)
        ing.reader, ing.pipeline = Mock(), Mock()
        empty, out = self.tmp / "A_10K_2023_3.txt", self.tmp / "A_10K_2023_3.node"
        empty.write_text("  \n\n", encoding="utf-8")
        self.assertTrue(ing.ingestion_example(str(empty), str(out)))
        self.assertEqual(json.loads(out.read_text()), [])
        ing.pipeline.run.assert_not_called()

        full, out2 = self.tmp / "A_10K_2023_4.txt", self.tmp / "A_10K_2023_4.node"
        full.write_text("Total revenue  1,234\n", encoding="utf-8")
        node = Mock()
        node.to_dict.return_value = {"class_name": "TextNode", "text": "Total revenue  1,234"}
        ing.pipeline.run.return_value = [node]
        ing.ingestion_example(str(full), str(out2))
        ing.reader.load_data.assert_called_once()
        self.assertEqual(json.loads(out2.read_text())[0]["text"], "Total revenue  1,234")


# ------------------------------------------------------ A2: search service options
class SearchServiceOptions(unittest.TestCase):
    def setUp(self):
        class App:
            def __init__(self, **kwargs):
                pass

            def _decorator(self, *args, **kwargs):
                return lambda f: f
            on_event = post = get = _decorator

        self.engine = Mock(name="SearchEngine")
        stubs = {
            "fastapi": stub("fastapi", FastAPI=App, Query=lambda *a, **k: None),
            "pydantic": stub("pydantic", BaseModel=object),
            "uvicorn": stub("uvicorn", run=Mock()),
            "search_engine": stub("search_engine", SearchEngine=self.engine),
            "tqdm": stub("tqdm", tqdm=lambda x, **k: x),
        }
        self.m = load_module("FinMRAGAgent/search_engine_api.py", "_test_search_api", stubs)

    def test_startup_passes_node_folder_and_model(self):
        self.m.node_dir_prefix = "bge_ingestion_pdftext"
        self.m.industry_name = "AerospaceDefense,Apparel"
        with patch.dict(os.environ, {"FINMRAG_EMBED_MODEL": "BAAI/bge-m3"}), \
                redirect_stdout(io.StringIO()):
            asyncio.run(self.m.startup_event())
        kwargs = self.engine.call_args.kwargs
        self.assertEqual(kwargs["node_dir_prefix"], "bge_ingestion_pdftext")
        self.assertEqual(kwargs["embed_model_name"], "BAAI/bge-m3")
        self.assertEqual(kwargs["industry"], "AerospaceDefense,Apparel")

    def test_defaults_are_upstream_defaults(self):
        if "FINMRAG_NODE_DIR" not in os.environ:
            self.assertIsNone(self.m.node_dir_prefix)
        with patch.object(sys, "argv", ["search_engine_api.py"]):
            args = self.m.arg_parse()
        self.assertEqual((args.host, args.port, args.node_dir_prefix, args.embed_model),
                         ("0.0.0.0", 8112, None, None))
        with patch.object(sys, "argv", ["search_engine_api.py", "--host", "127.0.0.1",
                                        "--node_dir_prefix", "bge_ingestion_pdftext"]):
            args = self.m.arg_parse()
        self.assertEqual((args.host, args.node_dir_prefix), ("127.0.0.1", "bge_ingestion_pdftext"))


# ------------------------------------------------------- A4: text experiments
class TextExperiments(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(AGENT))
        cls.entry = load_module("FinMRAGAgent/eval.py", "_test_eval_setup_a")

    @classmethod
    def tearDownClass(cls):
        sys.path.remove(str(AGENT))

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        bench = self.tmp / "data_bench"
        bench.mkdir()
        questions = [
            {"id": 1, "question": "What was total revenue in 2023?", "answer": "1234",
             "evidence_pages": ["A_10K_2023_3.jpg"]},
            {"id": 2, "question": "And in 2022?", "answer": "1100", "evidence_pages": ["A_10K_2023_9.jpg"]},
        ]
        (bench / "numerical_reasoning.json").write_text(json.dumps({"result": questions}), encoding="utf-8")
        self.text_dir = self.tmp / "FinMRAGAgent" / "data" / "FinanceReport" / "ppocr"
        self.text_dir.mkdir(parents=True)
        (self.text_dir / "A_10K_2023_3.txt").write_text("Total revenue  1,234  1,100\n", encoding="utf-8")
        (self.text_dir / "A_10K_2023_7.txt").write_text("\n", encoding="utf-8")
        (self.text_dir / "A_10K_2023_9.txt").write_text("Risk factors\n", encoding="utf-8")
        self.llm = Mock()
        self.llm.generate.return_value = "[Final Answer]: 1234"

    def model(self, experiment, **kwargs):
        llms = stub("llms.llm", LLM=Mock(return_value=self.llm))
        with patch.object(self.entry, "PROJECT_ROOT", str(self.tmp)), \
                patch.dict(sys.modules, {"llms.llm": llms}), redirect_stdout(io.StringIO()):
            return self.entry.MMRAG(experiment_type=experiment, **kwargs)

    @staticmethod
    def hit(filename, score):
        return {"node": {"id_": filename + str(score), "text": "chunk",
                         "metadata": {"filename": filename, "extension": ".txt"}}, "score": score}

    def test_text_rag_prompt_pages_and_recall_fields(self):
        model = self.model("text_rag", topk=2)
        model.search = Mock(return_value={"source_nodes": [
            self.hit("A_10K_2023_3.txt", 0.9), self.hit("A_10K_2023_3.txt", 0.8),  # two chunks, one page
            self.hit("A_10K_2023_7.txt", 0.7), self.hit("A_10K_2023_9.txt", 0.6)]})
        with redirect_stdout(io.StringIO()):
            sample = model.text_rag({"id": 1, "question": "What was total revenue in 2023?",
                                     "evidence_pages": ["A_10K_2023_3.jpg"]})
        self.assertEqual(sample["recall_pages"], ["A_10K_2023_3.jpg", "A_10K_2023_7.jpg"])
        self.assertEqual([n["node"]["metadata"]["file_name"] for n in sample["recall_results"]["source_nodes"]],
                         ["A_10K_2023_3.jpg", "A_10K_2023_7.jpg"])
        self.assertNotIn("text", sample["recall_results"]["source_nodes"][0]["node"])
        self.assertEqual(sample["empty_pages"], 1)
        kwargs = self.llm.generate.call_args.kwargs
        self.assertEqual(kwargs["image"], [])
        prompt = kwargs["query"]
        self.assertTrue(prompt.startswith(self.entry.numerical_reasoning_infer_prompt))
        self.assertIn("# Retrieved Documents\n" + self.entry.TEXT_EVIDENCE_NOTE, prompt)
        self.assertIn("## Page A_10K_2023_3\nTotal revenue  1,234  1,100", prompt)
        self.assertIn("## Page A_10K_2023_7\n" + self.entry.EMPTY_PAGE_TEXT, prompt)
        self.assertNotIn("A_10K_2023_9", prompt)
        self.assertTrue(prompt.endswith("# Question: What was total revenue in 2023?"))
        self.assertEqual(sample["response"], "[Final Answer]: 1234")

    def test_text_gold_rag_uses_evidence_pages_without_search(self):
        model = self.model("text_gold_rag")
        model.search = Mock()
        with redirect_stdout(io.StringIO()):
            sample = model.text_rag({"id": 2, "question": "And in 2022?", "evidence_pages": ["A_10K_2023_9.jpg"]})
        model.search.assert_not_called()
        prompt = self.llm.generate.call_args.kwargs["query"]
        self.assertIn("# Golden Documents\n", prompt)
        self.assertIn("## Page A_10K_2023_9\nRisk factors", prompt)
        self.assertEqual(sample["recall_pages"], ["A_10K_2023_9.jpg"])

    def test_missing_page_text_is_an_error(self):
        model = self.model("text_gold_rag")
        with self.assertRaises(FileNotFoundError), redirect_stdout(io.StringIO()):
            model.text_rag({"id": 3, "question": "q", "evidence_pages": ["A_10K_2023_99.jpg"]})

    def test_end_to_end_with_max_samples_and_recall(self):
        model = self.model("text_rag", max_samples=1, results_root=str(self.tmp / "results_subset"))
        model.search = Mock(return_value={"source_nodes": [self.hit("A_10K_2023_9.txt", 0.9),
                                                           self.hit("A_10K_2023_3.txt", 0.5)]})
        with redirect_stdout(io.StringIO()), patch("sys.stderr", io.StringIO()):
            output = Path(model.eval_dataset())
            model.eval_overall()
        self.assertEqual(output.parent.parent.parent.name, "results_subset")
        self.assertEqual(output.name, "text_rag_Qwen3-VL-8B-Instruct_numerical_reasoning.jsonl")
        rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r["id"] for r in rows], [1])        # only the first question
        metrics = json.loads(Path(str(output).replace(".jsonl", "_eval.json")).read_text())
        self.assertEqual(metrics["Recall@1"], 0.0)            # gold page 3 is ranked second
        self.assertEqual(metrics["Recall@5"], 1.0)

    def test_validation_and_cli_choices(self):
        with self.assertRaises(ValueError):
            self.model("text_rag", max_samples=0)
        with self.assertRaises(ValueError):
            self.model("text_only")
        self.assertIn("text_rag", self.entry.EXPERIMENT_TYPES)
        self.assertIn("text_gold_rag", self.entry.EXPERIMENT_TYPES)
        with patch.object(sys, "argv", ["eval.py", "--experiment_type", "text_rag", "--max_samples", "5",
                                        "--query_file", "fact_verify.json"]):
            args = self.entry.arg_parse()
        self.assertEqual((args.experiment_type, args.max_samples, args.text_dir_prefix),
                         ("text_rag", 5, "ppocr"))


if __name__ == "__main__":
    unittest.main()
