"""
Main backtesting engine — orchestrates the full pipeline:
  1. Load & clean data
  2. Compute factor signals
  3. Run walk-forward backtest
  4. Apply transaction costs
  5. Compute performance metrics & significance tests
  6. Print full results summary
"""

import sys
import os
import pandas as pd
import numpy as np

# Add project root to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.clean_data import clean_prices
from factors.momentum import compute_momentum, compute_forward_returns
from factors.mean_reversion import compute_reversal
from factors.factor_utils import clean_factor
from analytics.metrics import (
    information_coefficient,
    performance_summary,
    sharpe_ratio,
)
from analytics.significance import bootstrap_pvalue, deflated_sharpe_ratio
from backtest.transaction_costs import (
    apply_transaction_costs,
    estimate_turnover,
    print_cost_breakdown,
)
from backtest.walk_forward import (
    walk_forward_backtest,
    long_short_weights,
    long_only_weights,
)


def load_prices(path: str = None) -> pd.DataFrame:
    """Load price data from parquet file."""
    if path is None:
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "data", "prices.parquet")
    prices = pd.read_parquet(path)
    # Flatten MultiIndex columns if present (yfinance sometimes returns MultiIndex)
    if isinstance(prices.columns, pd.MultiIndex):
        prices.columns = prices.columns.get_level_values(0)
    print(f"Loaded {len(prices.columns)} stocks, {len(prices)} days")
    return prices


def momentum_signal(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute 12-1 month momentum factor scores from prices."""
    return compute_momentum(prices, lookback=252, skip=21)


def reversal_signal(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute 1-month mean-reversion factor scores from prices."""
    return compute_reversal(prices, lookback=21)


def composite_signal(prices: pd.DataFrame, mom_weight: float = 0.6,
                     rev_weight: float = 0.4) -> pd.DataFrame:
    """Blend momentum and reversal into a composite alpha signal."""
    mom = momentum_signal(prices)
    rev = reversal_signal(prices)
    # Align on common dates and tickers
    common_dates = mom.index.intersection(rev.index)
    common_tickers = mom.columns.intersection(rev.columns)
    blended = (mom_weight * mom.loc[common_dates, common_tickers]
               + rev_weight * rev.loc[common_dates, common_tickers])
    # Re-clean the blended signal cross-sectionally
    return blended.apply(clean_factor, axis=1)


def run_single_factor_test(prices: pd.DataFrame, signal_fn, factor_name: str,
                           long_short: bool = True):
    """Run a complete backtest for one factor."""
    print(f"\n{'='*60}")
    print(f"  FACTOR: {factor_name}")
    print(f"{'='*60}")

    # Weight function
    weight_fn = long_short_weights if long_short else long_only_weights

    # Walk-forward backtest
    result = walk_forward_backtest(
        prices=prices,
        signal_fn=signal_fn,
        weight_fn=weight_fn,
        min_train_months=12,
        hold_months=1,
    )

    gross_returns = result["returns"]

    # Transaction costs
    turnover = estimate_turnover(result["weights"])
    # Expand monthly turnover to daily (apply cost on rebalance days)
    daily_turnover = pd.Series(0.0, index=gross_returns.index)
    for date in turnover.index:
        if date in daily_turnover.index:
            daily_turnover.loc[date] = turnover.loc[date]
        else:
            # Find nearest trading day
            nearest = daily_turnover.index[daily_turnover.index >= date]
            if len(nearest) > 0:
                daily_turnover.loc[nearest[0]] = turnover.loc[date]

    net_returns = apply_transaction_costs(gross_returns, daily_turnover)

    # IC analysis
    print(f"\n--- Information Coefficient ---")
    all_scores = signal_fn(prices)
    fwd_rets = compute_forward_returns(prices, horizon=21)
    ic_result = information_coefficient(all_scores, fwd_rets)
    print(f"  IC mean : {ic_result['IC_mean']:.4f}")
    print(f"  IC std  : {ic_result['IC_std']:.4f}")
    print(f"  ICIR    : {ic_result['ICIR']:.4f}")

    # Performance
    print(f"\n--- Gross Performance ---")
    gross_metrics = performance_summary(gross_returns)

    print(f"\n--- Net Performance (after costs) ---")
    print_cost_breakdown()
    net_metrics = performance_summary(net_returns)

    # Significance
    print(f"\n--- Statistical Significance ---")
    pvalue, obs_sr, boot_srs = bootstrap_pvalue(net_returns, n_bootstrap=5000)
    dsr = deflated_sharpe_ratio(net_returns, n_trials=20)

    return {
        "factor": factor_name,
        "gross_returns": gross_returns,
        "net_returns": net_returns,
        "weights": result["weights"],
        "ic": ic_result,
        "gross_metrics": gross_metrics,
        "net_metrics": net_metrics,
        "pvalue": pvalue,
        "dsr": dsr,
    }


def run_full_backtest(prices_path: str = None):
    """Run the complete multi-factor alpha engine."""
    print("=" * 60)
    print("  MULTI-FACTOR ALPHA ENGINE — INDIAN EQUITY")
    print("=" * 60)

    # 1. Load and clean
    prices = load_prices(prices_path)
    prices = clean_prices(prices)

    # 2. Test individual factors
    mom_result = run_single_factor_test(
        prices, momentum_signal, "Momentum (12-1)", long_short=True
    )
    rev_result = run_single_factor_test(
        prices, reversal_signal, "Mean Reversion (1M)", long_short=True
    )

    # 3. Test composite factor
    composite_result = run_single_factor_test(
        prices, composite_signal, "Composite (60/40 Mom+Rev)", long_short=True
    )

    # 4. Summary comparison
    print(f"\n{'='*60}")
    print("  STRATEGY COMPARISON")
    print(f"{'='*60}")
    for r in [mom_result, rev_result, composite_result]:
        sr = sharpe_ratio(r["net_returns"])
        print(f"  {r['factor']:<30} | Net Sharpe: {sr:.3f} | "
              f"IC: {r['ic']['IC_mean']:.4f} | DSR: {r['dsr']:.3f}")

    return {
        "momentum": mom_result,
        "reversal": rev_result,
        "composite": composite_result,
        "prices": prices,
    }


if __name__ == "__main__":
    results = run_full_backtest()
