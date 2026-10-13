"""Dowload daily close prices from Yahoo Finance"""

import yfinance as yf

from config import BENCHMARK, END_DATE, RISK_FREE, START_DATE, STOCKS

def dowload_prices():
    data = yf.download(STOCKS + [BENCHMARK] + [RISK_FREE], start=START_DATE, end=END_DATE, auto_adjust=True)
    prices = data["Close"]

    prices = prices.dropna()

    prices.to_csv("prices.csv")

if __name__ == "__main__":
    dowload_prices()