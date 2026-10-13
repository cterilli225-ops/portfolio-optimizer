"""Config setting for the project"""

# Stock Tickers
STOCKS = ["MSFT", "GD", "TSM", "J", "GOOGL", "JPM", "NVDA", "MCD", "WMT", "JNJ"]

# Benchmark (S&P 500 ETF) and risk free rate (13-weel T-bill)

BENCHMARK = "SPY"
RISK_FREE = "^IRX"

# Data range
START_DATE = "2015-01-01"
END_DATE = "2026-01-01"

# Train and tes dates
TRAIN_START = "2015-01-01"
TRAIN_END = "2021-12-31"

TEST_START = "2022-01-01"
TEST_END = "2026-01-01"

# Inputs
TRADING_DAYS = 252
N_RANDOM_PORTFOLIOS = 5000
RANDOM_SEED = 42
