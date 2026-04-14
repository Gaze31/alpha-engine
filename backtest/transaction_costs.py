"""
Indian equity transaction cost model.

Components (one-way):
  - STT (Securities Transaction Tax): 0.1% on sell side
  - Brokerage: 0.03% per trade (discount broker)
  - Exchange fees (NSE): ~0.00325%
  - SEBI turnover fee: ~0.0001%
  - GST on brokerage: 18% of brokerage
  - Market impact (estimated): 0.05% for Nifty 50 large-caps

Reference: NSE circulars + typical discount broker fee schedules.
"""

import pandas as pd
import numpy as np


# Default cost parameters (one-way, as fraction of trade value)
DEFAULT_COSTS = {
    "stt_sell": 0.001,       # 0.1% on sell leg only
    "brokerage": 0.0003,     # 0.03% per leg
    "exchange_fee": 0.0000325,
    "sebi_fee": 0.000001,
    "gst_rate": 0.18,        # 18% GST on brokerage + exchange fees
    "market_impact": 0.0005, # 0.05% estimated slippage for large-caps
}


def one_way_cost(side: str = "buy", costs: dict = None) -> float:
    """Compute one-way transaction cost as a fraction.

    Args:
        side: 'buy' or 'sell'
        costs: dict of cost components, defaults to DEFAULT_COSTS
    """
    c = costs or DEFAULT_COSTS
    base = c["brokerage"] + c["exchange_fee"] + c["sebi_fee"]
    gst = (c["brokerage"] + c["exchange_fee"]) * c["gst_rate"]
    impact = c["market_impact"]
    stt = c["stt_sell"] if side == "sell" else 0.0
    return base + gst + impact + stt


def round_trip_cost(costs: dict = None) -> float:
    """Total cost for a full buy-then-sell round trip."""
    return one_way_cost("buy", costs) + one_way_cost("sell", costs)


def apply_transaction_costs(returns: pd.Series, turnover: pd.Series,
                            costs: dict = None) -> pd.Series:
    """Subtract transaction costs from a return series.

    Args:
        returns: daily or periodic strategy returns
        turnover: fraction of portfolio traded each period (0 to 2 for full rebalance)
        costs: cost parameters dict

    Returns:
        Net returns after costs
    """
    rt_cost = round_trip_cost(costs)
    # turnover of 2 = full rebalance (sell everything, buy everything)
    cost_drag = turnover * rt_cost / 2  # divide by 2 because turnover counts both legs
    net_returns = returns - cost_drag
    return net_returns


def estimate_turnover(weights: pd.DataFrame) -> pd.Series:
    """Estimate portfolio turnover from weight changes.

    Args:
        weights: DataFrame of portfolio weights (dates x tickers), rows sum to ~1

    Returns:
        Series of turnover per rebalance date (sum of absolute weight changes)
    """
    weight_changes = weights.diff().abs().sum(axis=1)
    # First period: assume full deployment
    weight_changes.iloc[0] = weights.iloc[0].abs().sum()
    return weight_changes


def print_cost_breakdown(costs: dict = None):
    """Print a readable breakdown of transaction costs."""
    c = costs or DEFAULT_COSTS
    buy = one_way_cost("buy", c)
    sell = one_way_cost("sell", c)
    rt = buy + sell
    print("Transaction cost breakdown (Indian equity):")
    print(f"  Buy-side cost  : {buy*100:.4f}%")
    print(f"  Sell-side cost : {sell*100:.4f}%")
    print(f"  Round-trip cost: {rt*100:.4f}%")
    print(f"  At monthly rebal (turnover~0.3): ~{rt*0.3*100:.3f}% drag/month")
