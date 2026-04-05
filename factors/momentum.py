import pandas as pd
import numpy as np
from factors.factor_utils import clean_factor

def compute_momentum(prices, lookback=252, skip=21):
    raw_mom = prices.shift(skip) / prices.shift(lookback) - 1
    monthly = raw_mom.resample("ME").last()
    cleaned = monthly.apply(clean_factor, axis=1)
    return cleaned

def compute_forward_returns(prices, horizon=21):
    fwd = prices.shift(-horizon) / prices - 1
    return fwd.resample("ME").last()
