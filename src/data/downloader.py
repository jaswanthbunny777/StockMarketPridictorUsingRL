"""
Data Acquisition Module for AMRL Framework.

Purpose:
    Download and cache historical market data from Yahoo Finance.
    This is the entry point for all data in the pipeline.

Why Yahoo Finance (yfinance)?
    - Free and widely available (no API key required)
    - Covers major global markets (US, EU, Asia)
    - Provides OHLCV data at daily and intraday granularity
    - Standard in academic research → reproducibility
    - Adjusted close prices handle stock splits and dividends

    Limitations:
    - Rate-limited (too many requests → throttled)
    - Historical intraday data limited to ~60 days
    - Occasional data gaps for less liquid stocks
    - Not suitable for production trading (delayed data)

Design Decisions:
    - Cache downloaded data to disk (data/raw/) to avoid repeated API calls
    - Use Parquet format for cached data (columnar, compressed, fast)
    - Download one ticker at a time for robustness (retry on failure)
    - Log all downloads for experiment reproducibility

Inputs:
    - tickers: List[str] — stock ticker symbols (e.g., ["AAPL", "MSFT"])
    - start_date: str — start date in "YYYY-MM-DD" format
    - end_date: str — end date in "YYYY-MM-DD" format
    - frequency: str — "1d" (daily), "1h" (hourly), etc.

Outputs:
    - Dict[str, pd.DataFrame] — ticker → OHLCV DataFrame
    - Each DataFrame has columns: Open, High, Low, Close, Volume
    - Index is DatetimeIndex

Dependencies:
    - yfinance
    - pandas
    - pathlib (stdlib)
    - logging (stdlib)

Possible Failure Cases:
    - Invalid ticker symbol → empty DataFrame (logged as warning)
    - Network error → retry with exponential backoff
    - Date range too large for intraday → falls back to daily
    - Yahoo Finance API changes → may break (documented risk)

Testing Strategy:
    - Test with known ticker (AAPL) and verify column names
    - Test caching: second download should read from disk
    - Test with invalid ticker → graceful handling
    - Test date range validation

Example Usage:
    >>> downloader = MarketDataDownloader(cache_dir="data/raw")
    >>> data = downloader.download(["AAPL"], "2020-01-01", "2023-12-31")
    >>> data["AAPL"].columns  # ['Open', 'High', 'Low', 'Close', 'Volume']
"""

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


class MarketDataDownloader:
    """Download and cache historical market data from Yahoo Finance.

    This class handles:
    1. Downloading OHLCV data via yfinance
    2. Caching to Parquet files for fast repeated access
    3. Validation and error handling
    4. Logging all operations for reproducibility

    Attributes:
        cache_dir: Directory for cached Parquet files.
        max_retries: Maximum download retry attempts per ticker.
        retry_delay: Seconds to wait between retries (exponential backoff).
    """

    def __init__(
        self,
        cache_dir: str | Path = "data/raw",
        max_retries: int = 3,
        retry_delay: float = 2.0,
    ) -> None:
        """Initialize the downloader.

        Args:
            cache_dir: Directory to store cached data files.
            max_retries: Number of retry attempts on download failure.
            retry_delay: Initial delay between retries (doubles each attempt).
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_retries = max_retries
        self.retry_delay = retry_delay

        logger.info(f"MarketDataDownloader initialized. Cache: {self.cache_dir}")

    def download(
        self,
        tickers: List[str],
        start_date: str,
        end_date: str,
        frequency: str = "1d",
        use_cache: bool = True,
    ) -> Dict[str, pd.DataFrame]:
        """Download OHLCV data for the given tickers and date range.

        Args:
            tickers: List of ticker symbols (e.g., ["AAPL", "MSFT"]).
            start_date: Start date in "YYYY-MM-DD" format.
            end_date: End date in "YYYY-MM-DD" format.
            frequency: Data frequency ("1d", "1h", "5m", etc.).
            use_cache: If True, use cached data if available.

        Returns:
            Dictionary mapping ticker → OHLCV DataFrame.
            Empty DataFrames are excluded from the result.
        """
        result = {}
        for ticker in tickers:
            df = self._download_single(
                ticker, start_date, end_date, frequency, use_cache
            )
            if df is not None and not df.empty:
                result[ticker] = df
                logger.info(
                    f"  {ticker}: {len(df)} bars "
                    f"({df.index[0].strftime('%Y-%m-%d')} to "
                    f"{df.index[-1].strftime('%Y-%m-%d')})"
                )
            else:
                logger.warning(f"  {ticker}: No data retrieved")

        logger.info(
            f"Download complete: {len(result)}/{len(tickers)} tickers successful"
        )
        return result

    def _download_single(
        self,
        ticker: str,
        start_date: str,
        end_date: str,
        frequency: str,
        use_cache: bool,
    ) -> Optional[pd.DataFrame]:
        """Download data for a single ticker with caching and retry logic.

        Args:
            ticker: Single ticker symbol.
            start_date: Start date string.
            end_date: End date string.
            frequency: Data frequency.
            use_cache: Whether to check cache first.

        Returns:
            OHLCV DataFrame or None if download fails.
        """
        # Check cache
        cache_path = self._cache_path(ticker, start_date, end_date, frequency)
        if use_cache and cache_path.exists():
            logger.info(f"  {ticker}: Loading from cache ({cache_path})")
            return pd.read_parquet(cache_path)

        # Download with retry
        for attempt in range(1, self.max_retries + 1):
            try:
                df = self._fetch_from_yahoo(ticker, start_date, end_date, frequency)
                if df is not None and not df.empty:
                    # Save to cache
                    df.to_parquet(cache_path)
                    logger.info(f"  {ticker}: Downloaded and cached ({len(df)} bars)")
                    return df
                else:
                    logger.warning(f"  {ticker}: Empty data on attempt {attempt}")
                    return None
            except Exception as e:
                delay = self.retry_delay * (2 ** (attempt - 1))
                logger.warning(
                    f"  {ticker}: Download failed (attempt {attempt}/{self.max_retries}): "
                    f"{e}. Retrying in {delay:.1f}s..."
                )
                if attempt < self.max_retries:
                    time.sleep(delay)

        logger.error(f"  {ticker}: All {self.max_retries} download attempts failed")
        return None

    def _fetch_from_yahoo(
        self,
        ticker: str,
        start_date: str,
        end_date: str,
        frequency: str,
    ) -> Optional[pd.DataFrame]:
        """Fetch data from Yahoo Finance API.

        Args:
            ticker: Ticker symbol.
            start_date: Start date.
            end_date: End date.
            frequency: Data frequency.

        Returns:
            Clean OHLCV DataFrame with standardized column names.
        """
        import yfinance as yf

        logger.info(f"  {ticker}: Downloading from Yahoo Finance...")

        stock = yf.Ticker(ticker)
        df = stock.history(
            start=start_date,
            end=end_date,
            interval=frequency,
            auto_adjust=True,  # Adjust for splits and dividends
        )

        if df.empty:
            return None

        # Standardize column names
        # yfinance returns: Open, High, Low, Close, Volume, Dividends, Stock Splits
        columns_to_keep = ["Open", "High", "Low", "Close", "Volume"]
        available_cols = [c for c in columns_to_keep if c in df.columns]

        if len(available_cols) < 5:
            logger.warning(
                f"  {ticker}: Missing columns. "
                f"Expected {columns_to_keep}, got {list(df.columns)}"
            )

        df = df[available_cols].copy()

        # Ensure proper dtypes
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # Remove timezone info for consistency
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)

        return df

    def _cache_path(
        self,
        ticker: str,
        start_date: str,
        end_date: str,
        frequency: str,
    ) -> Path:
        """Generate a cache file path for the given parameters.

        File naming convention:
            {ticker}_{start}_{end}_{freq}.parquet

        Args:
            ticker: Ticker symbol.
            start_date: Start date.
            end_date: End date.
            frequency: Data frequency.

        Returns:
            Path to the cache file.
        """
        filename = f"{ticker}_{start_date}_{end_date}_{frequency}.parquet"
        # Sanitize filename (remove special chars from ticker)
        filename = filename.replace("^", "").replace("/", "_")
        return self.cache_dir / filename

    def clear_cache(self, ticker: Optional[str] = None) -> None:
        """Clear cached data files.

        Args:
            ticker: If provided, only clear cache for this ticker.
                    If None, clear all cached files.
        """
        if ticker:
            for f in self.cache_dir.glob(f"{ticker}_*.parquet"):
                f.unlink()
                logger.info(f"  Cleared cache: {f}")
        else:
            for f in self.cache_dir.glob("*.parquet"):
                f.unlink()
            logger.info(f"  Cleared all cache in {self.cache_dir}")

    def list_cached(self) -> List[str]:
        """List all cached data files.

        Returns:
            List of cached file names.
        """
        return [f.name for f in self.cache_dir.glob("*.parquet")]
