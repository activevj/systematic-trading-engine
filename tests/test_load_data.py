"""Tests for data/load_data.py.

Network-dependent tests are skipped gracefully when offline or yfinance is
unavailable. The skip preserves CI greenness in offline environments.
"""

from __future__ import annotations

import importlib

import pytest

REQUIRED_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]

# Skip the whole module if yfinance is not installed.
yf_available = importlib.util.find_spec("yfinance") is not None
pytestmark = pytest.mark.skipif(
    not yf_available, reason="yfinance not installed"
)


def _try_load(**kwargs):  # type: ignore[return]
    """Attempt load_bars; skip on network errors."""
    from data.load_data import load_bars

    try:
        return load_bars(**kwargs)
    except Exception as exc:
        msg = str(exc).lower()
        if any(kw in msg for kw in ("connection", "timeout", "network", "ssl", "failed to fetch")):
            pytest.skip(f"Network unavailable: {exc}")
        raise


def test_returns_required_columns() -> None:
    df = _try_load(symbol="^NSEBANK", interval="1d", period="1mo")
    assert list(df.columns) == REQUIRED_COLUMNS


def test_non_empty() -> None:
    df = _try_load(symbol="^NSEBANK", interval="1d", period="1mo")
    assert len(df) > 0


def test_sorted_ascending_by_timestamp() -> None:
    df = _try_load(symbol="^NSEBANK", interval="1d", period="1mo")
    timestamps = df["timestamp"].tolist()
    assert timestamps == sorted(timestamps)


def test_no_nan_in_ohlc() -> None:
    df = _try_load(symbol="^NSEBANK", interval="1d", period="1mo")
    for col in ["open", "high", "low", "close"]:
        assert df[col].isna().sum() == 0, f"NaN found in column '{col}'"


def test_unknown_source_raises() -> None:
    from data.load_data import load_bars

    with pytest.raises(ValueError, match="Unknown source"):
        load_bars(source="bloomberg")  # type: ignore[arg-type]


def test_kite_missing_token_raises_environment_error() -> None:
    """Kite source raises EnvironmentError (not NotImplementedError) when creds absent."""
    import os
    from unittest.mock import patch

    # Ensure no token leaks from the real .env during CI.
    with patch.dict(os.environ, {"KITE_API_KEY": "dummy"}, clear=False):
        os.environ.pop("KITE_ACCESS_TOKEN", None)
        with patch("dotenv.load_dotenv"):
            from data.load_data import load_bars
            with pytest.raises(EnvironmentError, match="KITE_ACCESS_TOKEN"):
                load_bars(source="kite")
