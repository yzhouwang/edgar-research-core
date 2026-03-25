import unittest
from argparse import Namespace
from unittest.mock import patch

import sec_research


class _FakeAnswer:
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def to_dict(self) -> dict:
        return self._payload


class TestSecResearchFilingOnly(unittest.TestCase):
    def test_mode_choices_filing_only(self) -> None:
        self.assertEqual(sec_research.MODE_CHOICES, ["filing"])

    def test_filing_mode_keeps_citation_shape(self) -> None:
        args = Namespace(
            question="What are the main risk factors?",
            form_type="10-K",
            filing_date=None,
            date_gte=None,
            top_k=8,
            overview_all_docs=False,
            per_doc_k=1,
            llm_provider="openai-compatible",
            llm_model="moonshotai/Kimi-K2.5",
            llm_base_url="https://api.example.com/v1",
            db_path=None,
            collection="edgar_chunks",
        )
        expected = {
            "question": "q",
            "answer": "a [1]",
            "citations": [{"ref": 1, "form_type": "10-K"}],
        }
        with patch("sec_research.filing_answer", return_value=_FakeAnswer(expected)):
            payload = sec_research._run_filing_mode(args, ticker="MSFT", llm_key="dummy")

        self.assertEqual(payload["question"], "q")
        self.assertEqual(payload["answer"], "a [1]")
        self.assertEqual(payload["citations"][0]["ref"], 1)
        self.assertEqual(payload["mode"], "filing")


if __name__ == "__main__":
    unittest.main()
