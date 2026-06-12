# Model Card: Market Intelligence Agent

## Purpose

Market Intelligence Agent is a rule-based financial analytics system designed to analyze historical market data, identify risk conditions, rank assets, stress-test portfolios, and generate analyst-style research summaries.

## Intended Use

The system is intended for educational finance analysis, portfolio risk exploration, market data research, demonstrating explainable analytics, and student portfolio or internship applications.

## Not Intended For

The system is not intended for investment advice, live trading decisions, predicting future returns, replacing professional financial analysis, or managing real capital without further validation.

## Data Inputs

The system uses historical market data downloaded through yfinance.

Typical inputs include:

SPY, QQQ, AAPL, MSFT, NVDA, TSLA

## Outputs

The system produces risk and return metrics, Intelligence Scores, Risk Levels, Confidence Levels, Watchlist Status, Market Regime Classification, Portfolio Stress Tests, Correlation Analysis, Rule-based Analyst Notes, Markdown Reports, and Streamlit dashboard views.

## Scoring Logic

The Intelligence Score is based on annualized return, 6-month momentum, Sharpe ratio, volatility penalty, drawdown penalty, and beta penalty.

The score is designed to be explainable rather than predictive.

## Assumptions

The system assumes that historical price behavior can provide useful information about risk, momentum, and relative strength. It does not assume that past performance predicts future returns.

## Limitations

The system uses historical data only, has no fundamental company analysis, no valuation model yet, no transaction costs or taxes, no live order execution, no external LLM reasoning, and uses simplified beta-based stress tests.

## Risk Statement

This project is for research and educational purposes only. It should not be interpreted as financial advice.
