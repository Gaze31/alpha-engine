import numpy as np
import pandas as pd
from scipy.stats import spearmanr

def sharpe_ratio(returns, rf=0.065):
    ann_return = returns.mean() * 252
    ann_vol = returns.std() * np.sqrt(252)
    return (ann_return - rf) / ann_vol if ann_vol != 0 else 0

def max_drawdown(returns):
    cum = (1 + returns).cumprod()
    peak = cum.cummax()
    return ((cum - peak) / peak).min()

def calmar_ratio(returns):
    cagr = (1 + returns).prod() ** (252 / len(returns)) - 1
    mdd = max_drawdown(returns)
    return -cagr / mdd if mdd != 0 else 0

def information_coefficient(factor_scores, forward_returns):
    ic_list = []
    for date in factor_scores.index:
        if date not in forward_returns.index:
            continue
        f = factor_scores.loc[date].dropna()
        r = forward_returns.loc[date].dropna()
        common = f.index.intersection(r.index)
        if len(common) < 5:
            continue
        ic, _ = spearmanr(f[common], r[common])
        ic_list.append(ic)
    ic_series = pd.Series(ic_list)
    return {
        "IC_mean": ic_series.mean(),
        "IC_std": ic_series.std(),
        "ICIR": ic_series.mean() / ic_series.std() if ic_series.std() != 0 else 0,
        "IC_series": ic_series
    }

def performance_summary(returns):
    metrics = {
        "Sharpe ratio": round(sharpe_ratio(returns), 3),
        "Max drawdown": f"{max_drawdown(returns):.1%}",
        "Calmar ratio": round(calmar_ratio(returns), 3),
        "Ann. return": f"{returns.mean()*252:.1%}",
        "Ann. volatility": f"{returns.std()*np.sqrt(252):.1%}",
    }
    for k, v in metrics.items():
        print(f"  {k:<20}: {v}")
    return metrics
