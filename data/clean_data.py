"""
Data cleaning pipeline for Indian equity prices.
Handles missing values, outliers, and corporate-action artifacts.
"""

import pandas as pd
import numpy as np


def remove_stale_prices(prices: pd.DataFrame, max_flat_days: int = 10) -> pd.DataFrame:
    """Drop columns where price doesn't change for max_flat_days consecutive days.
    Stale prices usually indicate suspended trading or bad data."""
    mask = prices.diff().eq(0)
    stale = mask.rolling(max_flat_days).sum().ge(max_flat_days).any()
    dropped = prices.columns[stale].tolist()
    if dropped:
        print(f"  Dropped stale tickers: {dropped}")
    return prices.loc[:, ~stale]


def remove_return_outliers(prices: pd.DataFrame, z_thresh: float = 8.0) -> pd.DataFrame:
    """Replace single-day returns beyond z_thresh standard deviations with NaN,
    then forward-fill. Catches bad prints and unadjusted splits."""
    daily_ret = prices.pct_change()
    mu = daily_ret.mean()
    sigma = daily_ret.std()
    outlier_mask = ((daily_ret - mu) / sigma).abs() > z_thresh
    n_outliers = outlier_mask.sum().sum()
    if n_outliers > 0:
        print(f"  Nullified {n_outliers} return outliers (|z| > {z_thresh})")
    prices = prices.mask(outlier_mask.shift(-1).fillna(False).astype(bool))  # NaN the price that caused the spike
    return prices.ffill(limit=5)


def ensure_minimum_history(prices: pd.DataFrame, min_days: int = 504) -> pd.DataFrame:
    """Keep only stocks with at least min_days of non-NaN price data (~2 years)."""
    valid_counts = prices.notna().sum()
    keep = valid_counts[valid_counts >= min_days].index
    dropped = set(prices.columns) - set(keep)
    if dropped:
        print(f"  Dropped for short history: {list(dropped)}")
    return prices[keep]


def clean_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Full cleaning pipeline.

    Steps:
      1. Forward-fill gaps up to 5 days
      2. Remove tickers with stale (flat) prices
      3. Remove single-day return outliers
      4. Drop tickers with < 2 years of history
      5. Drop any remaining rows with NaN
    """
    print("Cleaning price data...")
    prices = prices.ffill(limit=5)
    prices = remove_stale_prices(prices)
    prices = remove_return_outliers(prices)
    prices = ensure_minimum_history(prices)
    prices = prices.dropna()
    print(f"  Clean data: {len(prices.columns)} stocks, {len(prices)} days")
    return prices
