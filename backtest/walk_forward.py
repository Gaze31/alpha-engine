"""
Walk-forward validation framework.

Avoids look-ahead bias by training/fitting on an expanding or rolling window
and testing on a strictly out-of-sample forward period.

Scheme (expanding window, monthly rebalance):
  - Train window: all data up to rebalance date
  - Test window: next `hold_period` trading days
  - Step forward by `hold_period` days and repeat
"""

import pandas as pd
import numpy as np
from typing import Callable, Dict, List, Tuple


def walk_forward_split(
    dates: pd.DatetimeIndex,
    min_train_months: int = 12,
    hold_months: int = 1,
) -> List[Tuple[pd.DatetimeIndex, pd.DatetimeIndex]]:
    """Generate expanding-window train/test date splits.

    Args:
        dates: full date index of the price data
        min_train_months: minimum months of history before first test
        hold_months: months in each test window

    Returns:
        List of (train_dates, test_dates) tuples
    """
    monthly_ends = dates.to_series().resample("ME").last().index
    splits = []

    for i in range(min_train_months, len(monthly_ends) - hold_months + 1, hold_months):
        train_end = monthly_ends[i - 1]
        test_start_idx = i
        test_end_idx = min(i + hold_months - 1, len(monthly_ends) - 1)
        test_end = monthly_ends[test_end_idx]

        train_dates = dates[dates <= train_end]
        test_dates = dates[(dates > train_end) & (dates <= test_end)]

        if len(test_dates) > 0:
            splits.append((train_dates, test_dates))

    print(f"Walk-forward: {len(splits)} folds, "
          f"first test {splits[0][1][0].strftime('%Y-%m')} → "
          f"last test {splits[-1][1][-1].strftime('%Y-%m')}")
    return splits


def walk_forward_backtest(
    prices: pd.DataFrame,
    signal_fn: Callable[[pd.DataFrame], pd.DataFrame],
    weight_fn: Callable[[pd.DataFrame], pd.DataFrame],
    min_train_months: int = 12,
    hold_months: int = 1,
) -> Dict:
    """Run a full walk-forward backtest.

    Args:
        prices: cleaned daily price DataFrame (dates x tickers)
        signal_fn: function(prices) -> factor scores DataFrame (monthly dates x tickers)
        weight_fn: function(factor_scores) -> portfolio weights DataFrame
        min_train_months: min training history before first live test
        hold_months: rebalance frequency in months

    Returns:
        dict with keys:
          - 'returns': pd.Series of daily OOS returns
          - 'weights': pd.DataFrame of portfolio weights at each rebalance
          - 'splits': the train/test splits used
    """
    splits = walk_forward_split(prices.index, min_train_months, hold_months)

    all_returns = []
    all_weights = []

    for train_dates, test_dates in splits:
        # 1. Compute signal on TRAINING data only (no look-ahead)
        train_prices = prices.loc[train_dates]
        scores = signal_fn(train_prices)

        # 2. Use the LAST available score to set weights for the test period
        if len(scores) == 0:
            continue
        latest_scores = scores.iloc[-1]

        # 3. Convert scores to weights
        weights = weight_fn(latest_scores)
        all_weights.append(pd.Series(weights, name=test_dates[0]))

        # 4. Compute daily returns in the test period using these weights
        test_prices = prices.loc[test_dates]
        daily_rets = test_prices.pct_change().iloc[1:]  # drop first NaN

        # Portfolio return = weighted sum of stock returns
        common_tickers = weights.index.intersection(daily_rets.columns)
        w = weights[common_tickers]
        w = w / w.abs().sum()  # normalise
        port_rets = daily_rets[common_tickers].mul(w).sum(axis=1)
        all_returns.append(port_rets)

    returns = pd.concat(all_returns).sort_index()
    weights_df = pd.DataFrame(all_weights).sort_index()

    print(f"Walk-forward OOS period: {returns.index[0].strftime('%Y-%m-%d')} → "
          f"{returns.index[-1].strftime('%Y-%m-%d')}, {len(returns)} trading days")

    return {
        "returns": returns,
        "weights": weights_df,
        "splits": splits,
    }


def long_short_weights(scores: pd.Series, n_long: int = 5, n_short: int = 5) -> pd.Series:
    """Convert cross-sectional factor scores to equal-weight long/short portfolio.

    Top n_long stocks get +1/n_long weight, bottom n_short get -1/n_short.
    """
    scores = scores.dropna().sort_values()
    if len(scores) < n_long + n_short:
        n_long = n_short = len(scores) // 2
    if n_long == 0:
        return pd.Series(dtype=float)

    shorts = scores.index[:n_short]
    longs = scores.index[-n_long:]

    weights = pd.Series(0.0, index=scores.index)
    weights[longs] = 1.0 / n_long
    weights[shorts] = -1.0 / n_short
    return weights


def long_only_weights(scores: pd.Series, n_long: int = 5) -> pd.Series:
    """Top-N equal-weight long-only portfolio from factor scores."""
    scores = scores.dropna().sort_values(ascending=False)
    top = scores.index[:n_long]
    weights = pd.Series(0.0, index=scores.index)
    weights[top] = 1.0 / n_long
    return weights
