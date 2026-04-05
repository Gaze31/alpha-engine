import numpy as np
import pandas as pd
from scipy.stats import norm
from analytics.metrics import sharpe_ratio

def bootstrap_pvalue(returns, n_bootstrap=10000):
    observed_sr = sharpe_ratio(returns)
    boot_srs = [sharpe_ratio(returns.sample(n=len(returns), replace=True)) for _ in range(n_bootstrap)]
    boot_srs = np.array(boot_srs)
    pvalue = np.mean(boot_srs >= observed_sr)
    print(f"  Observed Sharpe : {observed_sr:.3f}")
    print(f"  Bootstrap p-value: {pvalue:.4f}")
    print(f"  Significant?     : {'YES' if pvalue < 0.05 else 'NO'}")
    return pvalue, observed_sr, boot_srs

def deflated_sharpe_ratio(returns, n_trials=20):
    sr = sharpe_ratio(returns)
    n_obs = len(returns)
    skew = returns.skew()
    kurt = returns.kurtosis()
    gamma = 0.5772
    e_max = (1 - gamma) * norm.ppf(1 - 1/n_trials) + gamma * norm.ppf(1 - 1/(n_trials * np.e))
    sr_var = (1 + 0.5*sr**2 - skew*sr + (kurt/4)*sr**2) / (n_obs - 1)
    sr_std = np.sqrt(sr_var)
    dsr = norm.cdf((sr - e_max) / sr_std) if sr_std > 0 else 0
    print(f"  Deflated Sharpe  : {dsr:.3f}")
    print(f"  Interpretation   : {dsr*100:.0f}% prob of genuine alpha")
    return dsr
