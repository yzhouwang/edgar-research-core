import os
import requests
import requests_cache
from ratelimit import limits, sleep_and_retry
import logging

# Configure basic logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("edgar_client")

# SEC rate limit: max 10 requests per second. We use 8 per second to be safe.
CALLS = 8
RATE_LIMIT = 1

class EdgarClient:
    """Client for interacting with SEC EDGAR public APIs."""

    def __init__(self, user_agent=None, cache_name='edgar_cache'):
        # SEC requires User-Agent: Sample Company Name AdminContact@<sample company domain>.com
        self.user_agent = user_agent or os.environ.get(
            'SEC_USER_AGENT', 
            'PhaseADemoApp wusiwyzb5@gmail.com'
        )
        
        logger.info(f"Initializing EdgarClient with User-Agent: {self.user_agent}")
        logger.info(f"Using requests cache: {cache_name}.sqlite")

        # Use requests_cache to save API responses and document downloads
        self.session = requests_cache.CachedSession(
            cache_name, 
            backend='sqlite',
            expire_after=86400  # Cache for 1 day
        )
        self.session.headers.update({
            'User-Agent': self.user_agent,
            'Accept-Encoding': 'gzip, deflate'
        })
        self._ticker_to_cik = None

    @sleep_and_retry
    @limits(calls=CALLS, period=RATE_LIMIT)
    def _make_request(self, url):
        """Make a rate-limited request to the SEC API."""
        from_cache = False
        if hasattr(self.session.cache, 'has_url'):
            from_cache = self.session.cache.has_url(url)
        
        response = self.session.get(url)
        response.raise_for_status()

         # If it was actually cached in this request (requests_cache 0.8+ sets from_cache attribute)
        if getattr(response, 'from_cache', False):
            logger.debug(f"CACHE HIT: {url}")
        else:
            logger.info(f"FETCHED: {url}")
        return response

    def _load_tickers(self):
        """Load and cache the ticker to CIK mapping."""
        if self._ticker_to_cik is not None:
            return
        url = "https://www.sec.gov/files/company_tickers.json"
        logger.info("Loading ticker-to-CIK mapping...")
        response = self._make_request(url)
        data = response.json()
        
        # SEC format: {"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."}, ...}
        self._ticker_to_cik = {
            info["ticker"].upper(): str(info["cik_str"]).zfill(10)
            for info in data.values()
        }

    def get_cik(self, ticker):
        """Get CIK for a given stock ticker."""
        self._load_tickers()
        cik = self._ticker_to_cik.get(ticker.upper())
        if not cik:
            raise ValueError(f"Ticker '{ticker}' not found in SEC database.")
        return cik

    def get_submissions(self, cik_or_ticker):
        """Get all submissions (filings) for a given CIK or ticker."""
        # Convert ticker to CIK if necessary
        cik = cik_or_ticker if str(cik_or_ticker).isdigit() else self.get_cik(cik_or_ticker)
        cik = str(cik).zfill(10)
        
        url = f"https://data.sec.gov/submissions/CIK{cik}.json"
        logger.info(f"Fetching submissions for CIK {cik}...")
        response = self._make_request(url)
        return response.json()

    def download_filing(self, url):
        """Download a specific filing document text/HTML."""
        if not url.startswith('https://www.sec.gov/Archives/edgar/data/'):
            raise ValueError(f"Invalid SEC filing URL: {url}")
        
        logger.info(f"Downloading filing document: {url}")
        response = self._make_request(url)
        return response.text

    def list_filing_directory(self, cik, accession_num):
        """List files in one filing archive directory via SEC index.json."""
        cik = str(cik).zfill(10)
        acc_no_dashes = str(accession_num).replace("-", "")
        url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc_no_dashes}/index.json"
        response = self._make_request(url)
        payload = response.json()
        return payload.get("directory", {}).get("item", []) or []
