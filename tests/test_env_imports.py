"""Import checks for the embedding stack of the GPU environment.

The unit tests stub heavy libraries, so a broken pin in the lock file (for example
datasets 2.14.4 with a pyarrow that no longer has PyExtensionType) would not show up
there. Each import runs in its own interpreter, so real modules never leak into the
stubbed tests. A package that is not installed is skipped, so the tests also pass on
a laptop without the GPU stack.
Run with: python -m unittest discover -s tests
"""
import importlib.util
import subprocess
import sys
import unittest

MODULES = [
    "llama_index.embeddings.huggingface",
    "sentence_transformers",
    "colpali_engine",
    "FlagEmbedding",
]


def make_test(module):
    package = module.split(".")[0]

    @unittest.skipIf(importlib.util.find_spec(package) is None, f"{package} is not installed")
    def test(self):
        result = subprocess.run(
            [sys.executable, "-c", f"import {module}"],
            capture_output=True, text=True, timeout=600,
        )
        last_line = (result.stderr.strip().splitlines() or [""])[-1]
        self.assertEqual(result.returncode, 0, f"import {module} failed: {last_line}")

    return test


class EnvImports(unittest.TestCase):
    pass


for _module in MODULES:
    setattr(EnvImports, "test_import_" + _module.replace(".", "_"), make_test(_module))


if __name__ == "__main__":
    unittest.main()
