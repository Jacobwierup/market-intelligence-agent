from pathlib import Path

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from src.metrics import download_prices, calculate_asset_metrics
from src.summaries import generate_market_summary
from src.intelligence import (
    enrich_with_intelligence,
    detect_market_regime,
    investment_committee_summary
)
from src.portfolio import (
    calculate_portfolio_metrics,
    calculate_portfolio_stress,
    calculate_correlation_summary,
    add_watchlist_status,
    generate_portfolio_summary
)


st.set_page_config(
    page_title="Market Intelligence Agent",
    layout="wide"
)

st.title("Market Intelligence Agent")

st.write(
    "A Raspberry Pi hosted financial intelligence system with market data pipelines, "
    "risk analytics, explainable asset scoring, market regime detection, portfolio stress testing, "
    "correlation analysis, red flag alerts, and rule-based analyst summaries without external LLM APIs."
)

st.warning(
    "This system does not make predictions or investment recommendations. "
    "It identifies historical risk, momentum, and relative strength conditions."
)

st.sidebar.header("Settings")

ticker_input = st.sidebar.text_input(
    "Tickers",
    value="SPY, QQQ, AAPL, MSFT, NVDA, TSLA"
)

start_date = st.sidebar.text_input(
    "Start date",
    value="2023-01-01"
)

st.sidebar.subheader("Example Portfolio Weights")

default_weights = {
    "SPY": 0.25,
    "QQQ": 0.25,
    "AAPL": 0.15,
    "MSFT": 0.15,
    "NVDA": 0.10,
    "TSLA": 0.10
}

portfolio_weights = {}

for ticker, weight in default_weights.items():
    portfolio_weights[ticker] = st.sidebar.number_input(
        f"{ticker} weight",
        min_value=0.0,
        max_value=1.0,
        value=float(weight),
        step=0.05
    )

run_button = st.sidebar.button("Run analysis")

tickers = [ticker.strip().upper() for ticker in ticker_input.split(",") if ticker.strip()]

if run_button:
    if len(tickers) == 0:
        st.error("Please enter at least one ticker.")
        st.stop()

    Path("data").mkdir(exist_ok=True)

    with st.spinner("Downloading market data and calculating intelligence metrics..."):
        prices = download_prices(tickers, start_date=start_date)
        results = calculate_asset_metrics(prices)
        results = enrich_with_intelligence(results)
        results = add_watchlist_status(results)

        prices.to_csv("data/dashboard_prices.csv")
        results.to_csv("data/dashboard_metrics.csv", index=False)

    st.success("Analysis complete.")

    regime = detect_market_regime(results)
    committee = investment_committee_summary(results)

    usable_weights = {
        ticker: weight
        for ticker, weight in portfolio_weights.items()
        if ticker in prices.columns and weight > 0
    }

    portfolio_metrics = calculate_portfolio_metrics(prices, usable_weights)
    portfolio_stress = calculate_portfolio_stress(results, usable_weights)
    correlation_summary = calculate_correlation_summary(prices)
    portfolio_summary = generate_portfolio_summary(
        portfolio_metrics,
        portfolio_stress,
        correlation_summary
    )

    st.header("Market Regime Detection")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Current Regime", regime["Regime"])
    c2.metric("Average Volatility", f"{regime['Average Volatility']:.2%}")
    c3.metric("Average 6M Momentum", f"{regime['Average 6M Momentum']:.2%}")
    c4.metric("Negative Momentum Count", regime["Negative Momentum Count"])

    st.write(regime["Explanation"])

    st.header("Investment Committee Summary")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Most Attractive", committee["Most Attractive Asset"])
    c2.metric("Best Sharpe", committee["Best Risk-Adjusted Asset"])
    c3.metric("Strongest Momentum", committee["Strongest Momentum Asset"])
    c4.metric("Lowest Volatility", committee["Lowest Volatility Asset"])
    c5.metric("Highest Downside Risk", committee["Highest Downside Risk"])

    st.write(committee["Summary"])

    st.header("Portfolio Risk Engine")

    st.write(portfolio_summary)

    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Portfolio Annual Return", f"{portfolio_metrics['Annual Return']:.2%}")
    p2.metric("Portfolio Volatility", f"{portfolio_metrics['Volatility']:.2%}")
    p3.metric("Portfolio Sharpe", f"{portfolio_metrics['Sharpe Ratio']:.2f}")
    p4.metric("Portfolio Max Drawdown", f"{portfolio_metrics['Max Drawdown']:.2%}")

    st.subheader("Portfolio Stress Test")

    stress_display = portfolio_stress.copy()
    stress_display["Market Shock"] = stress_display["Market Shock"].map(lambda x: f"{x:.0%}")
    stress_display["Estimated Portfolio Move"] = stress_display["Estimated Portfolio Move"].map(lambda x: f"{x:.2%}")

    st.dataframe(stress_display, use_container_width=True)

    st.subheader("Correlation Concentration")

    c1, c2, c3 = st.columns(3)
    c1.metric("Average Correlation", f"{correlation_summary['Average Correlation']:.2f}")
    c2.metric("Concentration Risk", correlation_summary["Concentration Risk"])
    c3.metric("Highest Pair", correlation_summary["Highest Correlation Pair"])

    st.write(correlation_summary["Explanation"])

    st.subheader("Correlation Matrix")

    st.dataframe(
        correlation_summary["Correlation Matrix"].style.format("{:.2f}"),
        use_container_width=True
    )

    st.header("Market Overview")
    st.write(generate_market_summary(results))

    st.header("Asset Intelligence Ranking")

    ranked = results.sort_values("Intelligence Score", ascending=False)

    display_cols = [
        "Ticker",
        "Intelligence Score",
        "Risk Level",
        "Confidence Level",
        "Watchlist Status",
        "Total Return",
        "Annual Return",
        "Volatility",
        "Sharpe Ratio",
        "Max Drawdown",
        "1M Momentum",
        "3M Momentum",
        "6M Momentum",
        "Beta vs Benchmark"
    ]

    st.dataframe(
        ranked[display_cols].style.format({
            "Intelligence Score": "{:.1f}",
            "Total Return": "{:.2%}",
            "Annual Return": "{:.2%}",
            "Volatility": "{:.2%}",
            "Sharpe Ratio": "{:.2f}",
            "Max Drawdown": "{:.2%}",
            "1M Momentum": "{:.2%}",
            "3M Momentum": "{:.2%}",
            "6M Momentum": "{:.2%}",
            "Beta vs Benchmark": "{:.2f}"
        }),
        use_container_width=True
    )

    st.header("Normalized Performance")

    normalized = prices / prices.iloc[0]

    fig, ax = plt.subplots(figsize=(11, 6))
    for ticker in normalized.columns:
        ax.plot(normalized.index, normalized[ticker], label=ticker)

    ax.set_title("Normalized Price Performance")
    ax.set_xlabel("Date")
    ax.set_ylabel("Growth of $1")
    ax.legend()
    ax.grid(True)
    st.pyplot(fig)

    st.header("Intelligence and Risk Charts")

    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots(figsize=(8, 5))
        score_ranked = results.sort_values("Intelligence Score", ascending=False)
        ax.bar(score_ranked["Ticker"], score_ranked["Intelligence Score"])
        ax.set_title("Intelligence Score by Asset")
        ax.set_xlabel("Ticker")
        ax.set_ylabel("Score")
        ax.set_ylim(0, 100)
        ax.grid(axis="y")
        st.pyplot(fig)

    with col2:
        fig, ax = plt.subplots(figsize=(8, 5))
        sharpe_ranked = results.sort_values("Sharpe Ratio", ascending=False)
        ax.bar(sharpe_ranked["Ticker"], sharpe_ranked["Sharpe Ratio"])
        ax.set_title("Sharpe Ratio by Asset")
        ax.set_xlabel("Ticker")
        ax.set_ylabel("Sharpe Ratio")
        ax.grid(axis="y")
        st.pyplot(fig)

    col3, col4 = st.columns(2)

    with col3:
        fig, ax = plt.subplots(figsize=(8, 5))
        momentum_ranked = results.sort_values("6M Momentum", ascending=False)
        ax.bar(momentum_ranked["Ticker"], momentum_ranked["6M Momentum"])
        ax.set_title("6-Month Momentum by Asset")
        ax.set_xlabel("Ticker")
        ax.set_ylabel("6-Month Momentum")
        ax.grid(axis="y")
        st.pyplot(fig)

    with col4:
        fig, ax = plt.subplots(figsize=(8, 5))
        drawdown_ranked = results.sort_values("Max Drawdown", ascending=True)
        ax.bar(drawdown_ranked["Ticker"], drawdown_ranked["Max Drawdown"])
        ax.set_title("Maximum Drawdown by Asset")
        ax.set_xlabel("Ticker")
        ax.set_ylabel("Max Drawdown")
        ax.grid(axis="y")
        st.pyplot(fig)

    st.header("Rule-Based Analyst Notes")

    for _, row in ranked.iterrows():
        label = (
            f"{row['Ticker']} | Score {row['Intelligence Score']}/100 | "
            f"Risk: {row['Risk Level']} | Confidence: {row['Confidence Level']} | "
            f"Status: {row['Watchlist Status']}"
        )

        with st.expander(label):
            st.write(row["Explanation"])

            if row["Red Flags"]:
                st.error("Red flags: " + ", ".join(row["Red Flags"]))
            else:
                st.success("No major red flags detected.")

else:
    st.info("Choose tickers in the sidebar and press Run analysis.")
