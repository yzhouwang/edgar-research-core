import tempfile
import tomllib
import unittest
from pathlib import Path

from edgar_research_core.sample_index import ensure_sample_sparse_index
from qa import answer
from retriever import Retriever


class TestPackagingSmoke(unittest.TestCase):
    def test_pyproject_declares_core_identity_and_scripts(self) -> None:
        pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
        self.assertTrue(pyproject.exists())
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))

        self.assertEqual(data["project"]["name"], "edgar-research-core")
        scripts = data["project"]["scripts"]
        for key in [
            "edgar-core-fetch",
            "edgar-core-normalize",
            "edgar-core-chunk",
            "edgar-core-ingest",
            "edgar-core-qa",
            "edgar-core-research",
        ]:
            self.assertIn(key, scripts)

    def test_sample_index_supports_quick_local_answer(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            sparse_db = ensure_sample_sparse_index(str(Path(tmpdir) / "sample_sparse.db"))
            retriever = Retriever(
                db_path=str(Path(tmpdir) / "sample_chroma"),
                sparse_db_path=sparse_db,
                collection_name="edgar_chunks",
                allow_sparse_only=True,
            )

            chunks = retriever.retrieve("What are the primary revenue drivers?", ticker="MSFT", top_k=3)
            self.assertGreaterEqual(len(chunks), 1)

            result = answer(
                "What are the primary revenue drivers?",
                ticker="MSFT",
                top_k=3,
                retriever=retriever,
                llm_provider="extractive",
            )
            self.assertTrue(result.answer)
            self.assertGreaterEqual(len(result.citations), 1)


if __name__ == "__main__":
    unittest.main()
