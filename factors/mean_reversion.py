import pandas as pd
from factors.factor_utils import clean_factor

def compute_reversal(prices, lookback=21):
    raw_return = prices / prices.shift(lookback) - 1
    raw_reversal = -raw_return
    monthly = raw_reversal.resample("ME").last()
    cleaned = monthly.apply(clean_factor, axis=1)
    return cleaned
