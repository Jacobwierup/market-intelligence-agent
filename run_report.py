from datetime import date
from pathlib import Path

import pandas as pd

from src.metrics import download_prices, calculate_asset_metrics
from src.summaries import generate_asset_summary, generate_market_summary
from src.intelligence import enrich_with_intelligence, detect_market_regime, investment_committee_summary
from src.portfolio import calculate_portfolio_metrics, calculate_portfolio_stress, calculate_correlation_summary, add_watchlist_status, generate_portfolio_summary

tickers = ["SPY", "QQQ", "AAPL", "MSFT", "NVDA", "TSLA"]

Path("data").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)

print("Downloading market data...")
prices = download_prices(tickers, start_date="2023-01-01")
prices.to_csv("data/prices.csv")

print("Calculating metrics...")
results = calculate_asset_metrics(prices)
results = enrich_with_intelligence(results)
results = add_watchlist_status(results)
results.to_csv("data/market_metrics.csv", index=False)

today = date.today().isoformat()
report_path = f"reports/market_brief_{today}.md"

print("Generating research brief...")

with open(report_path, "w") as f:
    f.write(f"# Market Intelligence Brief: {today}\n\n")

    regime = detect_market_regime(results)
    committee = investment_committee_summary(results)

    f.write("## Market Overview\n\n")
    f.write(generate_market_summary(results))
    f.write("\n\n")

    f.write("## Market Regime Detection\n\n")
    f.write(f"**Current regime:** {regime['Regime']}\n\n")
    f.write(regime["Explanation"])
    f.write("\n\n")
    f.write(f"Average volatility: {regime['Average Volatility']:.2%}\n\n")
    f.write(f"Average 6-month momentum: {regime['Average 6M Momentum']:.2%}\n\n")

    f.write("## Investment Committee Summary\n\n")
    f.write(f"Most attractive asset: **{committee['Most Attractive Asset']}**\n\n")
    f.write(f"Best risk-adjusted asset: **{committee['Best Risk-Adjusted Asset']}**\n\n")
    f.write(f"Strongest momentum asset: **{committee['Strongest Momentum Asset']}**\n\n")
    f.write(f"Lowest volatility asset: **{committee['Lowest Volatility Asset']}**\n\n")
    f.write(f"Highest downside risk: **{committee['Highest Downside Risk']}**\n\n")
    f.write(committee["Summary"])
    f.write("\n\n")

    portfolio_weights = {
        "SPY": 0.25,
        "QQQ": 0.25,
        "AAPL": 0.15,
        "MSFT": 0.15,
        "NVDA": 0.10,
        "TSLA": 0.10
    }

    portfolio_metrics = calculate_portfolio_metrics(prices, portfolio_weights)
    portfolio_stress = calculate_portfolio_stress(results, portfolio_weights)
    correlation_summary = calculate_correlation_summary(prices)

    f.write("## Portfolio Risk Engine\n\n")
    f.write(generate_portfolio_summary(portfolio_metrics, portfolio_stress, correlation_summary))
    f.write("\n\n")

    f.write("### Example Portfolio Weights\n\n")
    weights_table = []
    for ticker, weight in portfolio_weights.items():
        weights_table.append({"Ticker": ticker, "Weight": weight})
    f.write(pd.DataFrame(weights_table).to_markdown(index=False))
    f.write("\n\n")

    f.write("### Portfolio Stress Test\n\n")
    f.write(portfolio_stress.to_markdown(index=False))
    f.write("\n\n")

    f.write("### Correlation Concentration Summary\n\n")
    f.write(f"Average correlation: {correlation_summary['Average Correlation']:.2f}\n\n")
    f.write(f"Concentration risk: **{correlation_summary['Concentration Risk']}**\n\n")
    f.write(f"Highest correlation pair: {correlation_summary['Highest Correlation Pair']} "
            f"({correlation_summary['Highest Correlation']:.2f})\n\n")
    f.write(f"Lowest correlation pair: {correlation_summary['Lowest Correlation Pair']} "
            f"({correlation_summary['Lowest Correlation']:.2f})\n\n")

    f.write("## Charts\n\n")
    f.write("![Normalized Performance](../charts/normalized_performance.png)\n\n")
    f.write("![Sharpe Ranking](../charts/sharpe_ranking.png)\n\n")
    f.write("![Momentum Ranking](../charts/momentum_ranking.png)\n\n")
    f.write("![Drawdown Ranking](../charts/drawdown_ranking.png)\n\n")

    f.write("## Asset Ranking by Intelligence Score\n\n")
    ranked = results.sort_values("Intelligence Score", ascending=False)
    f.write(ranked[[
        "Ticker",
        "Intelligence Score",
        "Risk Level",
        "Confidence Level",
        "Watchlist Status",
        "Total Return",
        "Volatility",
        "Sharpe Ratio",
        "Max Drawdown",
        "6M Momentum"
    ]].to_markdown(index=False))
    f.write("\n\n")

    f.write("## Asset-by-Asset Research Notes\n\n")
    for _, row in ranked.iterrows():
        f.write(f"### {row['Ticker']}\n\n")
        f.write(row["Explanation"])
        f.write("\n\n")

        if row["Red Flags"]:
            f.write("Red flags: " + ", ".join(row["Red Flags"]))
            f.write("\n\n")
        else:
            f.write("Red flags: none detected.\n\n")

    f.write("## Methodology\n\n")
    f.write(
        "This report uses historical adjusted closing prices to calculate return, "
        "annualized volatility, Sharpe ratio, maximum drawdown, momentum, beta, "
        "explainable intelligence scores, risk levels, confidence levels, red flags, "
        "and market regime classification. The written summaries are generated locally "
        "using rule-based logic rather than an external LLM API. This system does not "
        "make predictions or investment recommendations. It identifies historical risk, "
        "momentum, and relative strength conditions.\n"
    )

print(f"Saved report to {report_path}")
print(results.to_string(index=False))
