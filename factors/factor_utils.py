import pandas as pd
import numpy as np

def winsorise(series, lower=0.01, upper=0.99):
    lo = series.quantile(lower)
    hi = series.quantile(upper)
    return series.clip(lo, hi)

def cross_section_zscore(series):
    mean = series.mean()
    std = series.std()
    if std == 0:
        return series * 0
    return (series - mean) / std

def clean_factor(raw_factor):
    winsorised = winsorise(raw_factor.dropna())
    return cross_section_zscore(winsorised)
