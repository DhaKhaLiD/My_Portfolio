"""Data access and preprocessing utilities for Coinbase Exchange candles."""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Iterable, List, Sequence

import numpy as np
import pandas as pd
import requests

COINBASE_API_URL = "https://api.exchange.coinbase.com"
MAX_CANDLES_PER_REQUEST = 300


@dataclass
class Candle:
    """Represents a single OHLCV candle."""

    timestamp: dt.datetime
    low: float
    high: float
    open: float
    close: float
    volume: float

    @classmethod
    def from_api_row(cls, row: Sequence[float]) -> "Candle":
        ts = dt.datetime.fromtimestamp(row[0], tz=dt.timezone.utc)
        return cls(timestamp=ts, low=row[1], high=row[2], open=row[3], close=row[4], volume=row[5])


def _paginate_time_range(start: dt.datetime, end: dt.datetime, granularity: int) -> Iterable[tuple[dt.datetime, dt.datetime]]:
    """Yield sub ranges that satisfy Coinbase candle pagination limits."""

    step = dt.timedelta(seconds=granularity * MAX_CANDLES_PER_REQUEST)
    current = start
    while current < end:
        chunk_end = min(current + step, end)
        yield current, chunk_end
        current = chunk_end


def fetch_candles(
    product_id: str,
    start: dt.datetime,
    end: dt.datetime,
    *,
    granularity: int = 3_600,
) -> List[Candle]:
    """Fetch candles from Coinbase Exchange public API."""

    headers = {"User-Agent": "MyPortfolioBot/1.0"}
    candles: List[Candle] = []
    for chunk_start, chunk_end in _paginate_time_range(start, end, granularity):
        params = {
            "start": chunk_start.isoformat(),
            "end": chunk_end.isoformat(),
            "granularity": granularity,
        }
        response = requests.get(
            f"{COINBASE_API_URL}/products/{product_id}/candles",
            params=params,
            headers=headers,
            timeout=10,
        )
        response.raise_for_status()
        data = response.json()
        for row in data:
            candles.append(Candle.from_api_row(row))

    candles.sort(key=lambda c: c.timestamp)
    return candles


def build_4h_candles(candles: Sequence[Candle]) -> pd.DataFrame:
    """Aggregate candles into four-hour bars."""

    df = pd.DataFrame([c.__dict__ for c in candles])
    if df.empty:
        raise ValueError("No candles supplied")

    df = df.set_index("timestamp")
    ohlc_dict = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    resampled = df.resample("4H", closed="left", label="left").agg(ohlc_dict)
    resampled.dropna(inplace=True)
    return resampled


def add_technical_indicators(candles: pd.DataFrame) -> pd.DataFrame:
    """Append technical indicator features to a candle DataFrame."""

    df = candles.copy()
    df["return"] = df["close"].pct_change()
    df["log_return"] = np.log(df["close"].replace(0, np.nan)).diff()
    df["volatility"] = df["return"].rolling(window=14).std() * np.sqrt(6)  # scale 4h returns to daily volatility
    df["momentum"] = df["close"].pct_change(periods=3)
    df["rsi"] = compute_rsi(df["close"], period=14)
    df.dropna(inplace=True)
    return df


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))
