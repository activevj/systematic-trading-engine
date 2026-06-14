"""Tests for the Kite Connect loader in data/load_data.py.

All tests are fully offline: KiteConnect is monkeypatched so no real API
credentials or network access are required. Live tests are skip-by-default
(set KITE_LIVE_TESTS=1 env var + valid .env to run them).
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

# ── helpers ──────────────────────────────────────────────────────────────────

SAMPLE_RECORDS: list[dict[str, Any]] = [
    {"date": datetime(2024, 1, 2, 9, 15), "open": 100.0, "high": 102.0, "low": 99.0,  "close": 101.0, "volume": 0},
    {"date": datetime(2024, 1, 2, 9, 20), "open": 101.0, "high": 103.0, "low": 100.0, "close": 102.0, "volume": 0},
    {"date": datetime(2024, 1, 3, 9, 15), "open": 102.0, "high": 105.0, "low": 101.0, "close": 104.0, "volume": 0},
]

REQUIRED_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]


def _make_mock_kite(records: list[dict[str, Any]] | None = None) -> MagicMock:
    """Return a MagicMock that mimics the KiteConnect instance."""
    kite = MagicMock()
    kite.historical_data.return_value = records if records is not None else SAMPLE_RECORDS
    return kite


# ── patch helpers ────────────────────────────────────────────────────────────
# load_dotenv and KiteConnect are lazy-imported *inside* _load_kite so they
# don't exist as attributes of data.load_data.  We must patch them at their
# source-module locations so Python picks up the mock when it executes
# "from dotenv import load_dotenv" / "from kiteconnect import KiteConnect".

def _kite_patches(kite_instance: MagicMock):
    """Stack both source-level patches as a single context manager."""
    from contextlib import ExitStack

    class _Combined:
        def __enter__(self_inner):
            self_inner._stack = ExitStack()
            self_inner._stack.__enter__()
            self_inner._stack.enter_context(patch("dotenv.load_dotenv"))
            self_inner._stack.enter_context(
                patch("kiteconnect.KiteConnect", return_value=kite_instance)
            )
            return self_inner

        def __exit__(self_inner, *args):
            return self_inner._stack.__exit__(*args)

    return _Combined()


# ── Test 1: output schema and columns ────────────────────────────────────────

def test_kite_output_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    """load_bars(source='kite') returns exactly the required columns."""
    mock_kite = _make_mock_kite()
    monkeypatch.setenv("KITE_API_KEY", "test_key")
    monkeypatch.setenv("KITE_ACCESS_TOKEN", "test_token")

    with _kite_patches(mock_kite):
        from data.load_data import load_bars
        df = load_bars(symbol="NIFTY BANK", interval="5minute", period="5d", source="kite")

    assert list(df.columns) == REQUIRED_COLUMNS
    assert len(df) == len(SAMPLE_RECORDS)
    assert df["timestamp"].dtype == "datetime64[ns]"


def test_kite_output_sorted_ascending(monkeypatch: pytest.MonkeyPatch) -> None:
    """Returned rows are sorted ascending by timestamp."""
    reversed_records = list(reversed(SAMPLE_RECORDS))
    mock_kite = _make_mock_kite(reversed_records)
    monkeypatch.setenv("KITE_API_KEY", "test_key")
    monkeypatch.setenv("KITE_ACCESS_TOKEN", "test_token")

    with _kite_patches(mock_kite):
        from data.load_data import load_bars
        df = load_bars(symbol="NIFTY BANK", interval="5minute", period="5d", source="kite")

    timestamps = df["timestamp"].tolist()
    assert timestamps == sorted(timestamps)


# ── Test 2: missing credentials raise clear errors ───────────────────────────

def test_missing_access_token_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KITE_API_KEY", "test_key")
    monkeypatch.delenv("KITE_ACCESS_TOKEN", raising=False)

    with _kite_patches(_make_mock_kite()):
        from data.load_data import _load_kite
        with pytest.raises(EnvironmentError, match="KITE_ACCESS_TOKEN"):
            _load_kite("NIFTY BANK", "5minute", "5d")


def test_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KITE_API_KEY", raising=False)
    monkeypatch.setenv("KITE_ACCESS_TOKEN", "test_token")

    with _kite_patches(_make_mock_kite()):
        from data.load_data import _load_kite
        with pytest.raises(EnvironmentError, match="KITE_API_KEY"):
            _load_kite("NIFTY BANK", "5minute", "5d")


# ── Test 3: interval normalisation ───────────────────────────────────────────

@pytest.mark.parametrize("interval,expected_kite", [
    ("5m",       "5minute"),
    ("5minute",  "5minute"),
    ("1d",       "day"),
    ("day",      "day"),
    ("60m",      "60minute"),
    ("1h",       "60minute"),
    ("15minute", "15minute"),
])
def test_interval_normalisation(
    interval: str, expected_kite: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    mock_kite = _make_mock_kite()
    monkeypatch.setenv("KITE_API_KEY", "test_key")
    monkeypatch.setenv("KITE_ACCESS_TOKEN", "test_token")

    with _kite_patches(mock_kite):
        from data.load_data import load_bars
        load_bars(symbol="NIFTY BANK", interval=interval, period="5d", source="kite")

    # historical_data is called positionally: (token, from, to, interval)
    args, _ = mock_kite.historical_data.call_args
    assert args[3] == expected_kite


def test_unknown_interval_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KITE_API_KEY", "test_key")
    monkeypatch.setenv("KITE_ACCESS_TOKEN", "test_token")

    with _kite_patches(_make_mock_kite()):
        from data.load_data import _load_kite
        with pytest.raises(ValueError, match="Unknown interval"):
            _load_kite("NIFTY BANK", "7minute", "5d")


# ── Test 4: chunking — multiple historical_data calls for a long period ──────

def test_chunking_calls_api_multiple_times(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_kite = _make_mock_kite([])
    monkeypatch.setenv("KITE_API_KEY", "test_key")
    monkeypatch.setenv("KITE_ACCESS_TOKEN", "test_token")

    with _kite_patches(mock_kite):
        with patch("data.load_data.time.sleep"):
            from data.load_data import load_bars
            # 5minute: limit=100d, chunk=90d; 200d period -> at least 3 chunks
            load_bars(symbol="NIFTY BANK", interval="5minute", period="200d", source="kite")

    assert mock_kite.historical_data.call_count >= 3


# ── Test 5: a failing chunk is skipped, not fatal ────────────────────────────

def test_chunk_error_is_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_kite = MagicMock()
    mock_kite.historical_data.side_effect = [
        Exception("old data unavailable"),
        SAMPLE_RECORDS,
    ]
    monkeypatch.setenv("KITE_API_KEY", "test_key")
    monkeypatch.setenv("KITE_ACCESS_TOKEN", "test_token")

    with _kite_patches(mock_kite):
        with patch("data.load_data.time.sleep"):
            from data.load_data import load_bars
            df = load_bars(symbol="NIFTY BANK", interval="5minute", period="100d", source="kite")

    assert list(df.columns) == REQUIRED_COLUMNS
    assert len(df) == len(SAMPLE_RECORDS)


# ── Test 6: unknown symbol falls back to instruments() API ───────────────────

def test_unknown_symbol_uses_instruments_api(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_kite = _make_mock_kite()
    mock_kite.instruments.return_value = [
        {"tradingsymbol": "MYSTOCK", "instrument_token": 999999, "exchange": "NSE"},
    ]
    monkeypatch.setenv("KITE_API_KEY", "test_key")
    monkeypatch.setenv("KITE_ACCESS_TOKEN", "test_token")

    with _kite_patches(mock_kite):
        with patch("data.load_data.time.sleep"):
            from data.load_data import load_bars
            load_bars(symbol="MYSTOCK", interval="day", period="5d", source="kite")

    mock_kite.instruments.assert_called_once_with("NSE")
    args, _ = mock_kite.historical_data.call_args
    assert args[0] == 999999


def test_completely_unknown_symbol_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_kite = _make_mock_kite()
    mock_kite.instruments.return_value = []

    monkeypatch.setenv("KITE_API_KEY", "test_key")
    monkeypatch.setenv("KITE_ACCESS_TOKEN", "test_token")

    with _kite_patches(mock_kite):
        from data.load_data import _load_kite
        with pytest.raises(ValueError, match="not found on NSE"):
            _load_kite("NONEXISTENT", "day", "5d")


# ── Live test (skipped unless KITE_LIVE_TESTS=1) ─────────────────────────────

@pytest.mark.skipif(
    os.getenv("KITE_LIVE_TESTS", "0") != "1",
    reason="Set KITE_LIVE_TESTS=1 with valid .env to run live Kite tests",
)
def test_live_kite_load() -> None:
    from data.load_data import load_bars
    df = load_bars(symbol="NIFTY BANK", interval="day", period="30d", source="kite")
    assert list(df.columns) == REQUIRED_COLUMNS
    assert len(df) > 0
    assert df["timestamp"].is_monotonic_increasing
