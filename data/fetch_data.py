import yfinance as yf
import pandas as pd

TICKERS = [
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS",
    "ICICIBANK.NS", "HINDUNILVR.NS", "ITC.NS", "SBIN.NS",
    "BAJFINANCE.NS", "MARUTI.NS", "ASIANPAINT.NS", "WIPRO.NS",
    "AXISBANK.NS", "LT.NS", "SUNPHARMA.NS", "TATASTEEL.NS",
    "KOTAKBANK.NS", "TITAN.NS", "NESTLEIND.NS", "ONGC.NS"
]

def fetch_prices():
    print("Downloading price data...")
    raw = yf.download(TICKERS, start="2019-01-01", end="2024-01-01", auto_adjust=True)
    prices = raw["Close"].copy()
    prices = prices.dropna(thresh=int(len(prices) * 0.9), axis=1)
    prices = prices.ffill(limit=5)
    print(f"Downloaded {len(prices.columns)} stocks, {len(prices)} trading days")
    return prices

if __name__ == "__main__":
    prices = fetch_prices()
    prices.to_parquet("data/prices.parquet")
    print("Saved to data/prices.parquet")
