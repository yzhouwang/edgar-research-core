import tempfile
import unittest
from unittest.mock import MagicMock
from unittest.mock import patch

import fetch_filings


class _FakeClient:
    def get_submissions(self, _ticker):
        return {
            "cik": "789019",
            "tickers": ["MSFT"],
            "filings": {
                "recent": {
                    "form": ["10-K", "8-K"],
                    "accessionNumber": ["0001-0001", "0002-0002"],
                    "primaryDocument": ["a.htm", "b.htm"],
                    "reportDate": ["2025-07-30", "2025-09-15"],
                    "filingDate": ["2025-07-30", "2025-09-15"],
                }
            },
        }


class TestFetchForms(unittest.TestCase):
    def test_resolve_target_forms_with_csv_and_spaces(self) -> None:
        forms = fetch_filings._resolve_target_forms(["10-K, 10-Q", "8-k"])
        self.assertEqual(set(forms.keys()), {"10-K", "10-Q", "8-K"})

    def test_resolve_target_forms_rejects_unsupported(self) -> None:
        with self.assertRaises(ValueError):
            fetch_filings._resolve_target_forms(["XYZ-1"])

    def test_download_company_filings_respects_form_filter(self) -> None:
        called_forms = []

        def _fake_download(*, form, **_kwargs):
            called_forms.append(form)
            return True

        with tempfile.TemporaryDirectory() as tmpdir, patch("fetch_filings.EdgarClient", return_value=_FakeClient()), patch(
            "fetch_filings.download_filing_doc",
            side_effect=lambda client, cik, accession_num, primary_doc, report_date, form, label, output_dir: _fake_download(
                form=form
            ),
        ):
            fetch_filings.download_company_filings("MSFT", output_dir=tmpdir, forms=["10-K"])

        self.assertEqual(called_forms, ["10-K"])

    def test_main_accepts_ticker_alias(self) -> None:
        with patch("fetch_filings.download_company_filings", new=MagicMock()) as mocked:
            with patch("sys.argv", ["fetch_filings.py", "--ticker", "MSFT", "--forms", "10-K"]):
                fetch_filings.main()
        mocked.assert_called_once()
        args, kwargs = mocked.call_args
        self.assertEqual(args[0], "MSFT")
        self.assertEqual(kwargs["forms"], ["10-K"])


if __name__ == "__main__":
    unittest.main()
