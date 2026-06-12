import yfinance as yf
import pandas as pd
import numpy as np


def download_prices(tickers, start_date="2023-01-01"):
    data = yf.download(
        tickers,
        start=start_date,
        auto_adjust=True,
        progress=False
    )

    if data.empty:
        raise ValueError("No data downloaded.")

    close = data["Close"]

    if isinstance(close, pd.Series):
        close = close.to_frame(name=tickers[0])

    close = close.dropna(how="all")
    return close


def max_drawdown(price_series):
    wealth = price_series / price_series.iloc[0]
    drawdown = wealth / wealth.cummax() - 1
    return drawdown.min()


def calculate_asset_metrics(prices):
    results = []

    benchmark = "SPY" if "SPY" in prices.columns else prices.columns[0]
    benchmark_returns = prices[benchmark].pct_change().dropna()

    for ticker in prices.columns:
        series = prices[ticker].dropna()

        if len(series) < 100:
            continue

        returns = series.pct_change().dropna()

        total_return = series.iloc[-1] / series.iloc[0] - 1
        annual_return = (1 + total_return) ** (252 / len(returns)) - 1
        volatility = returns.std() * np.sqrt(252)
        sharpe = annual_return / volatility if volatility != 0 else np.nan
        drawdown = max_drawdown(series)

        momentum_1m = series.iloc[-1] / series.iloc[-21] - 1 if len(series) > 21 else np.nan
        momentum_3m = series.iloc[-1] / series.iloc[-63] - 1 if len(series) > 63 else np.nan
        momentum_6m = series.iloc[-1] / series.iloc[-126] - 1 if len(series) > 126 else np.nan

        beta = np.nan
        if ticker != benchmark:
            aligned = pd.concat([returns, benchmark_returns], axis=1).dropna()
            if len(aligned) > 30:
                covariance = aligned.iloc[:, 0].cov(aligned.iloc[:, 1])
                benchmark_variance = aligned.iloc[:, 1].var()
                beta = covariance / benchmark_variance if benchmark_variance != 0 else np.nan

        results.append({
            "Ticker": ticker,
            "Total Return": total_return,
            "Annual Return": annual_return,
            "Volatility": volatility,
            "Sharpe Ratio": sharpe,
            "Max Drawdown": drawdown,
            "1M Momentum": momentum_1m,
            "3M Momentum": momentum_3m,
            "6M Momentum": momentum_6m,
            "Beta vs Benchmark": beta
        })

    return pd.DataFrame(results)
