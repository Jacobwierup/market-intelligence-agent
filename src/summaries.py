def describe_momentum(row):
    ticker = row["Ticker"]
    momentum = row["6M Momentum"]

    if momentum > 0.40:
        return f"{ticker} shows very strong 6-month momentum, suggesting powerful recent outperformance."
    if momentum > 0.15:
        return f"{ticker} shows positive 6-month momentum, indicating a constructive trend."
    if momentum > 0:
        return f"{ticker} has slightly positive momentum, but the trend is not especially strong."
    return f"{ticker} has negative 6-month momentum, suggesting recent weakness."


def describe_risk(row):
    ticker = row["Ticker"]
    vol = row["Volatility"]
    drawdown = row["Max Drawdown"]

    if vol > 0.45 or drawdown < -0.50:
        return f"{ticker} carries elevated risk, with high volatility or a large historical drawdown."
    if vol > 0.25 or drawdown < -0.30:
        return f"{ticker} has moderate-to-high risk and may experience large swings."
    return f"{ticker} has a relatively controlled risk profile compared with more volatile assets."


def describe_sharpe(row):
    ticker = row["Ticker"]
    sharpe = row["Sharpe Ratio"]

    if sharpe > 1.0:
        return f"{ticker} has strong risk-adjusted performance based on its Sharpe ratio."
    if sharpe > 0.6:
        return f"{ticker} has acceptable risk-adjusted performance."
    if sharpe > 0:
        return f"{ticker} has weak but positive risk-adjusted performance."
    return f"{ticker} has poor risk-adjusted performance over the tested period."


def generate_asset_summary(row):
    return " ".join([
        describe_momentum(row),
        describe_risk(row),
        describe_sharpe(row)
    ])


def generate_market_summary(results):
    best_momentum = results.sort_values("6M Momentum", ascending=False).iloc[0]
    best_sharpe = results.sort_values("Sharpe Ratio", ascending=False).iloc[0]
    lowest_risk = results.sort_values("Volatility", ascending=True).iloc[0]
    worst_drawdown = results.sort_values("Max Drawdown", ascending=True).iloc[0]

    summary = []

    summary.append(
        f"The strongest 6-month momentum is currently shown by {best_momentum['Ticker']}."
    )
    summary.append(
        f"The best risk-adjusted profile based on Sharpe ratio is {best_sharpe['Ticker']}."
    )
    summary.append(
        f"The lowest volatility asset in the universe is {lowest_risk['Ticker']}."
    )
    summary.append(
        f"The largest historical drawdown belongs to {worst_drawdown['Ticker']}, indicating elevated downside risk."
    )

    return " ".join(summary)
