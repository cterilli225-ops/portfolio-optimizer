"""Mean-variance portfolio optimization with an out-of-sample backtest.

1. Estimate expected returns and the covariance matrix from 2015-2021 (training) data.
2. Generate random portfolios and find the max-Sharpe and min-volatility portfolios with SciPy.
3. Hold those weights through 2022-2025 (test) and compare against equal weight and SPY."""


import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from config import (
    BENCHMARK, N_RANDOM_PORTFOLIOS, RANDOM_SEED, RISK_FREE,
    STOCKS, TEST_END, TEST_START, TRADING_DAYS, TRAIN_END, TRAIN_START,
)
import random

def main():
    stock_train, stock_test, spy_test, rf_train, rf_test = load_data()

    # Annualized inputs from training data only (avoids look-ahead bias)
    an_returns = stock_train.mean() * TRADING_DAYS
    cov_matrix = stock_train.cov() * TRADING_DAYS

    # Random portfolios
    random.seed(RANDOM_SEED)
    results = random_portfolios(an_returns, cov_matrix, rf_train)

    # Optimized portfolios
    ms_w, mv_w = optimize(an_returns, cov_matrix, rf_train)
    eq_w = np.ones(len(STOCKS)) / len(STOCKS)

    weights = pd.DataFrame({"Max Sharpe": ms_w, "Min Vol": mv_w, "Equal Weight": eq_w}, index=STOCKS)
    print(f"Risk-free rate: train {rf_train:.2%}, test {rf_test:.2%}\n")
    print("Portfolio weights (fit on training data):")
    print(weights.round(3), "\n")
    print(f"Training Sharpe: max-Sharpe {sharpe(ms_w, an_returns, cov_matrix, rf_train):.2f}, "
          f"best random {results['sharpe'].max():.2f}\n")

    # Out-of-sample backtest (weights held constant, rebalanced daily)
    test_returns = pd.DataFrame({
        "Max Sharpe": stock_test @ ms_w,
        "Min Vol": stock_test @ mv_w,
        "Equal Weight": stock_test @ eq_w,
        "SPY": spy_test,
    })

    summary = performance_summary(test_returns, rf_test)
    print(f"Out-of-sample performance ({TEST_START[:4]}-{TEST_END[:4]}):")
    print(summary.round(3))

    plot_frontier(results, an_returns, cov_matrix, ms_w, mv_w)
    plot_growth(test_returns)
    plt.show()



def load_data():
    prices = pd.read_csv("prices.csv", index_col=0, parse_dates=True)

    returns = prices.pct_change().dropna()

    stock_train = returns[STOCKS].loc[TRAIN_START:TRAIN_END]
    stock_test = returns[STOCKS].loc[TEST_START:TEST_END]

    spy_test = returns[BENCHMARK].loc[TEST_START:TEST_END]

    rf_train = prices[RISK_FREE].loc[:"2021"].mean() / 100
    rf_test = prices[RISK_FREE].loc["2022":"2025"].mean() / 100

    return stock_train, stock_test, spy_test, rf_train, rf_test

# ---------------------------------------------------------------------------
# Portfolio math
# ---------------------------------------------------------------------------

def port_return(w, an_returns):
    return np.sum(w * an_returns)


def port_vol(w, cov_matrix):
    return np.sqrt(w @ cov_matrix @ w)


def sharpe(w, an_returns, cov_matrix, rf):
    return (port_return(w, an_returns) - rf) / port_vol(w, cov_matrix)


def weight():
    """Random long-only weights that sum to 1."""
    weights = [random.uniform(0, 1) for _ in STOCKS]
    total = sum(weights)
    return np.array([w / total for w in weights])


def random_portfolios(an_returns, cov_matrix, rf):
    results = []
    for _ in range(N_RANDOM_PORTFOLIOS):
        w = weight()
        results.append([port_vol(w, cov_matrix), port_return(w, an_returns), sharpe(w, an_returns, cov_matrix, rf)])
    return pd.DataFrame(results, columns=["vol", "return", "sharpe"])


def optimize(an_returns, cov_matrix, rf):
    """Max-Sharpe and min-volatility portfolios (weights sum to 1, no shorting)."""
    n = len(STOCKS)
    start = np.ones(n) / n
    bounds = [(0, 1)] * n
    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1}

    max_sharpe = minimize(lambda w: -sharpe(w, an_returns, cov_matrix, rf),
                          start, bounds=bounds, constraints=constraints)
    min_vol = minimize(lambda w: port_vol(w, cov_matrix),
                       start, bounds=bounds, constraints=constraints)

    return max_sharpe.x, min_vol.x


def efficient_frontier(an_returns, cov_matrix, min_ret, points=50):
    """Lowest volatility possible at each target return."""
    n = len(STOCKS)
    start = np.ones(n) / n
    bounds = [(0, 1)] * n
    targets = np.linspace(min_ret, an_returns.max(), points)

    vols = []
    for target in targets:
        constraints = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1},
            {"type": "eq", "fun": lambda w, t=target: port_return(w, an_returns) - t},
        ]
        result = minimize(lambda w: port_vol(w, cov_matrix), start, bounds=bounds, constraints=constraints)
        vols.append(result.fun if result.success else np.nan)

    return vols, targets


# ---------------------------------------------------------------------------
# Backtest metrics
# ---------------------------------------------------------------------------

def max_drawdown(daily):
    growth = (1 + daily).cumprod()
    peak = growth.cummax()
    return ((growth - peak) / peak).min()


def performance_summary(test_returns, rf):
    summary = pd.DataFrame({
        "Total Return": (1 + test_returns).prod() - 1,
        "Annual Return": test_returns.mean() * TRADING_DAYS,
        "Volatility": test_returns.std() * np.sqrt(TRADING_DAYS),
    })
    summary["Sharpe"] = (summary["Annual Return"] - rf) / summary["Volatility"]
    summary["Max Drawdown"] = test_returns.apply(max_drawdown)
    return summary


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def plot_frontier(results, an_returns, cov_matrix, ms_w, mv_w):
    plt.figure(figsize=(9, 6))
    plt.scatter(results["vol"], results["return"], c=results["sharpe"], cmap="viridis", s=5)
    plt.colorbar(label="Sharpe ratio")

    vols, rets = efficient_frontier(an_returns, cov_matrix, port_return(mv_w, an_returns))
    plt.plot(vols, rets, color="black", linewidth=2, label="Efficient frontier")

    plt.scatter(port_vol(ms_w, cov_matrix), port_return(ms_w, an_returns),
                color="red", marker="*", s=300, edgecolor="black", label="Max Sharpe", zorder=3)
    plt.scatter(port_vol(mv_w, cov_matrix), port_return(mv_w, an_returns),
                color="blue", marker="*", s=300, edgecolor="black", label="Min Volatility", zorder=3)

    plt.xlabel("Volatility (risk)")
    plt.ylabel("Expected return")
    plt.title(f"Efficient frontier ({TRAIN_START[:4]}-{TRAIN_END[:4]})")
    plt.legend()
    plt.tight_layout()
    plt.savefig("efficient_frontier.png", dpi=150)


def plot_growth(test_returns):
    growth = (1 + test_returns).cumprod() * 10000
    growth.plot(figsize=(10, 5))
    plt.title(f"Growth of $10,000 ({TEST_START[:4]}-{TEST_END[:4]})")
    plt.ylabel("Portfolio value ($)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("backtest_growth.png", dpi=150)


if __name__ == "__main__":
    main()












