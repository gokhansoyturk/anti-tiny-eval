"""Cross-asset market data loader (cached OHLCV) and strictly causal feature builder."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .volatility import causal_ewma_horizon_vol

ASSET_PANEL: dict[str, dict[str, Any]] = {
    "HG=F": {
        "label": "Copper",
        "asset_class": "Commodity",
        "annual_days": 252.0,
        "drop_weekends": True,
    },
    "CL=F": {
        "label": "WTI Crude",
        "asset_class": "Energy",
        "annual_days": 252.0,
        "drop_weekends": True,
    },
    "GC=F": {
        "label": "Gold",
        "asset_class": "Precious Metal",
        "annual_days": 252.0,
        "drop_weekends": True,
    },
    "SPY": {
        "label": "S&P 500",
        "asset_class": "Equity",
        "annual_days": 252.0,
        "drop_weekends": True,
    },
    "EURUSD=X": {
        "label": "EUR/USD",
        "asset_class": "FX",
        "annual_days": 252.0,
        "drop_weekends": True,
    },
    "BTC-USD": {
        "label": "Bitcoin",
        "asset_class": "Crypto",
        "annual_days": 365.0,
        "drop_weekends": False,
    },
    "TLT": {
        "label": "20Y+ Treasury",
        "asset_class": "Rates",
        "annual_days": 252.0,
        "drop_weekends": True,
    },
}

FEATURE_COLS: tuple[str, ...] = (
    "ret_1d",
    "ret_5d",
    "ret_10d",
    "ret_20d",
    "ret_60d",
    "vol_ewma_5d",
    "vol_ewma_20d",
    "vol_ratio_5_20",
    "hl_range_20d",
    "z_ret_5d",
    "z_ret_20d",
    "z_ret_60d",
    "close_sma20_ratio",
    "close_sma60_ratio",
    "rsi_14_centered",
    "drawdown_60d",
)


def _cache_filename(ticker: str) -> str:
    return ticker.replace("=", "_").replace("-", "_") + ".csv"


def _clean_ohlcv_df(df_in: pd.DataFrame, *, drop_weekends: bool) -> pd.DataFrame:
    df = df_in.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Normalize column names
    rename_map = {}
    for c in df.columns:
        cl = str(c).strip().lower()
        if cl in ("open", "high", "low", "close", "volume"):
            rename_map[c] = cl.capitalize()
    df = df.rename(columns=rename_map)

    if "Close" not in df.columns:
        raise ValueError(f"OHLCV frame missing Close column: {list(df.columns)}")
    for col in ("Open", "High", "Low"):
        if col not in df.columns:
            df[col] = df["Close"]
    if "Volume" not in df.columns:
        df["Volume"] = 0.0

    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    idx = pd.to_datetime(df.index)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    df.index = idx.normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()

    # Drop invalid / non-positive settlements (e.g. WTI front-month negative print 2020-04-20)
    valid = np.isfinite(df["Close"].to_numpy()) & (df["Close"].to_numpy() > 0.0)
    df = df.loc[valid].copy()
    df["Open"] = np.where(np.isfinite(df["Open"]) & (df["Open"] > 0.0), df["Open"], df["Close"])
    df["High"] = np.where(np.isfinite(df["High"]) & (df["High"] > 0.0), df["High"], df["Close"])
    df["Low"] = np.where(np.isfinite(df["Low"]) & (df["Low"] > 0.0), df["Low"], df["Close"])
    df["Volume"] = np.where(np.isfinite(df["Volume"]) & (df["Volume"] >= 0.0), df["Volume"], 0.0)

    if drop_weekends:
        df = df.loc[df.index.dayofweek < 5].copy()
    return df


def download_or_load_asset(
    ticker: str,
    cache_dir: str | Path,
    start: str = "2010-01-01",
    end: str = "2026-11-30",
    refresh: bool = False,
) -> pd.DataFrame:
    """Load cached OHLCV CSV or fetch via ``yfinance`` with retry and cleaning.

    Requires optional ``[experiments]`` dependencies (``pandas`` and, when
    downloading, ``yfinance``).

    Parameters
    ----------
    ticker:
        Yahoo Finance ticker symbol (e.g., ``"HG=F"``, ``"SPY"``, ``"BTC-USD"``).
    cache_dir:
        Directory containing or receiving normalized CSV caches.
    start:
        Inclusive ISO start date passed to ``yfinance.download``.
    end:
        Exclusive ISO end date passed to ``yfinance.download``.
    refresh:
        If ``True``, bypass any existing local CSV cache and re-download.

    Returns
    -------
    pd.DataFrame
        Cleaned OHLCV DataFrame indexed by UTC-naive normalized dates with
        columns ``["Open", "High", "Low", "Close", "Volume"]``.

    Raises
    ------
    RuntimeError
        If downloading fails across 3 retry attempts.
    """
    meta = ASSET_PANEL.get(ticker, {"drop_weekends": True})
    drop_weekends = bool(meta.get("drop_weekends", True))
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    cpath = cdir / _cache_filename(ticker)

    if cpath.exists() and not refresh:
        raw = pd.read_csv(cpath, index_col=0, parse_dates=True)
        return _clean_ohlcv_df(raw, drop_weekends=drop_weekends)

    import yfinance as yf

    last_err: Exception | None = None
    for attempt in range(3):
        try:
            raw = yf.download(
                tickers=ticker,
                start=start,
                end=end,
                interval="1d",
                auto_adjust=False,
                progress=False,
            )
            if raw is not None and not raw.empty:
                cleaned = _clean_ohlcv_df(raw, drop_weekends=drop_weekends)
                if len(cleaned) >= 200:
                    cleaned.to_csv(cpath, index_label="Date")
                    return cleaned
        except Exception as exc:
            last_err = exc
        time.sleep(1.5 * (attempt + 1))

    raise RuntimeError(f"Failed to download {ticker} after 3 attempts (last_err={last_err})")


def build_causal_features(df: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    """Build 16 strictly causal scale-invariant features, ``sigma_h``, and forward ``y_h``.

    All columns in ``FEATURE_COLS`` and ``sigma_h`` depend exclusively on OHLC bars
    ``<= t``. Only the target column ``y_h`` references ``close[t + horizon]``, leaving
    the final ``horizon`` rows as ``NaN`` (never dropped here so callers can test
    feature causality without altering array alignment).

    Parameters
    ----------
    df:
        OHLCV DataFrame containing at least ``Close``, ``High``, and ``Low``.
    horizon:
        Forward log-return horizon ``H`` in bars.

    Returns
    -------
    pd.DataFrame
        DataFrame aligned with ``df.index`` containing ``Close``, the 16 feature
        columns listed in ``FEATURE_COLS``, ``sigma_h``, and forward target ``y_h``.
    """
    h = max(int(horizon), 1)
    close = pd.to_numeric(df["Close"], errors="coerce").astype(np.float64)
    high = pd.to_numeric(df["High"], errors="coerce").astype(np.float64)
    low = pd.to_numeric(df["Low"], errors="coerce").astype(np.float64)

    log_c = np.log(np.maximum(close, 1e-12))
    ret_1d = log_c.diff().fillna(0.0)
    ret_5d = log_c.diff(5)
    ret_10d = log_c.diff(10)
    ret_20d = log_c.diff(20)
    ret_60d = log_c.diff(60)

    r_np = ret_1d.to_numpy(dtype=np.float64)
    vol_5 = causal_ewma_horizon_vol(r_np, horizon=1, decay=0.70, min_init=10, floor=1e-4)
    vol_20 = causal_ewma_horizon_vol(r_np, horizon=1, decay=0.94, min_init=20, floor=1e-4)
    sigma_h = causal_ewma_horizon_vol(r_np, horizon=h, decay=0.94, min_init=20, floor=1e-4)

    vol_5_s = pd.Series(vol_5, index=df.index)
    vol_20_s = pd.Series(vol_20, index=df.index)
    vol_ratio = (vol_5_s / np.maximum(vol_20_s, 1e-6)) - 1.0

    hl_rel = (high - low) / np.maximum(close, 1e-12)
    hl_range_20d = hl_rel.rolling(20, min_periods=10).mean()

    z_ret_5d = ret_5d / np.maximum(vol_20_s * math.sqrt(5.0), 1e-6)
    z_ret_20d = ret_20d / np.maximum(vol_20_s * math.sqrt(20.0), 1e-6)
    z_ret_60d = ret_60d / np.maximum(vol_20_s * math.sqrt(60.0), 1e-6)

    sma_20 = close.rolling(20, min_periods=10).mean()
    sma_60 = close.rolling(60, min_periods=30).mean()
    close_sma20_ratio = (close / np.maximum(sma_20, 1e-12)) - 1.0
    close_sma60_ratio = (close / np.maximum(sma_60, 1e-12)) - 1.0

    # Strictly causal Wilder RSI(14), centered in [-0.5, +0.5]
    delta = close.diff().fillna(0.0)
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    rs = gain / np.maximum(loss, 1e-12)
    rsi_14 = 100.0 - (100.0 / (1.0 + rs))
    rsi_14_centered = (rsi_14 / 100.0) - 0.5

    roll_max_60 = close.rolling(60, min_periods=20).max()
    drawdown_60d = (close / np.maximum(roll_max_60, 1e-12)) - 1.0

    # Forward H-step log return (strictly excluded from FEATURE_COLS)
    y_h = log_c.shift(-h) - log_c

    out = pd.DataFrame(
        {
            "Close": close,
            "ret_1d": ret_1d,
            "ret_5d": ret_5d,
            "ret_10d": ret_10d,
            "ret_20d": ret_20d,
            "ret_60d": ret_60d,
            "vol_ewma_5d": vol_5_s,
            "vol_ewma_20d": vol_20_s,
            "vol_ratio_5_20": vol_ratio,
            "hl_range_20d": hl_range_20d,
            "z_ret_5d": z_ret_5d,
            "z_ret_20d": z_ret_20d,
            "z_ret_60d": z_ret_60d,
            "close_sma20_ratio": close_sma20_ratio,
            "close_sma60_ratio": close_sma60_ratio,
            "rsi_14_centered": rsi_14_centered,
            "drawdown_60d": drawdown_60d,
            "sigma_h": sigma_h,
            "y_h": y_h,
        },
        index=df.index,
    )
    return out
