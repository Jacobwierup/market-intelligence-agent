import numpy as np
import pandas as pd


def normalize_weights(weights):
    total = sum(weights.values())

    if total == 0:
        raise ValueError("Portfolio weights cannot sum to zero.")

    return {ticker: weight / total for ticker, weight in weights.items()}


def calculate_portfolio_metrics(prices, weights):
    weights = normalize_weights(weights)

    available_tickers = [ticker for ticker in weights if ticker in prices.columns]

    if len(available_tickers) == 0:
        raise ValueError("No portfolio tickers were found in the price data.")

    portfolio_prices = prices[available_tickers].dropna()
    portfolio_returns = portfolio_prices.pct_change().dropna()

    weight_vector = np.array([weights[ticker] for ticker in available_tickers])
    weighted_returns = portfolio_returns @ weight_vector

    cumulative = (1 + weighted_returns).cumprod()

    total_return = cumulative.iloc[-1] - 1
    annual_return = (1 + total_return) ** (252 / len(weighted_returns)) - 1
    volatility = weighted_returns.std() * np.sqrt(252)
    sharpe = annual_return / volatility if volatility != 0 else np.nan

    drawdown = cumulative / cumulative.cummax() - 1
    max_drawdown = drawdown.min()

    correlation_matrix = portfolio_returns.corr()

    return {
        "Portfolio Tickers": available_tickers,
        "Weights": weights,
        "Total Return": total_return,
        "Annual Return": annual_return,
        "Volatility": volatility,
        "Sharpe Ratio": sharpe,
        "Max Drawdown": max_drawdown,
        "Cumulative Returns": cumulative,
        "Drawdown Series": drawdown,
        "Correlation Matrix": correlation_matrix
    }


def calculate_stress_test(results, market_shocks=None):
    if market_shocks is None:
        market_shocks = [-0.05, -0.10, -0.20]

    rows = []

    for _, row in results.iterrows():
        ticker = row["Ticker"]
        beta = row["Beta vs Benchmark"]

        if pd.isna(beta):
            beta = 1.0

        for shock in market_shocks:
            estimated_move = beta * shock

            rows.append({
                "Ticker": ticker,
                "Market Shock": shock,
                "Estimated Move": estimated_move,
                "Beta Used": beta
            })

    return pd.DataFrame(rows)


def calculate_portfolio_stress(results, weights, market_shocks=None):
    if market_shocks is None:
        market_shocks = [-0.05, -0.10, -0.20]

    weights = normalize_weights(weights)

    rows = []

    for shock in market_shocks:
        estimated_loss = 0
        contributors = []

        for ticker, weight in weights.items():
            asset = results[results["Ticker"] == ticker]

            if len(asset) == 0:
                continue

            beta = asset["Beta vs Benchmark"].iloc[0]

            if pd.isna(beta):
                beta = 1.0

            asset_move = beta * shock
            contribution = weight * asset_move
            estimated_loss += contribution

            contributors.append({
                "Ticker": ticker,
                "Contribution": contribution,
                "Weight": weight,
                "Beta": beta
            })

        largest_contributor = None
        if contributors:
            largest_contributor = sorted(
                contributors,
                key=lambda item: item["Contribution"]
            )[0]["Ticker"]

        rows.append({
            "Market Shock": shock,
            "Estimated Portfolio Move": estimated_loss,
            "Largest Downside Contributor": largest_contributor
        })

    return pd.DataFrame(rows)


def calculate_correlation_summary(prices):
    returns = prices.pct_change().dropna()
    corr = returns.corr()

    pairs = []

    columns = list(corr.columns)

    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            pairs.append({
                "Pair": f"{columns[i]} / {columns[j]}",
                "Correlation": corr.iloc[i, j]
            })

    pair_df = pd.DataFrame(pairs).sort_values("Correlation", ascending=False)

    avg_correlation = pair_df["Correlation"].mean() if len(pair_df) else np.nan
    highest_pair = pair_df.iloc[0] if len(pair_df) else None
    lowest_pair = pair_df.iloc[-1] if len(pair_df) else None

    if pd.isna(avg_correlation):
        concentration_risk = "Unknown"
        explanation = "Not enough assets to calculate correlation concentration."
    elif avg_correlation > 0.75:
        concentration_risk = "High"
        explanation = "Most assets move closely together, suggesting elevated concentration risk."
    elif avg_correlation > 0.50:
        concentration_risk = "Medium"
        explanation = "Several assets are meaningfully correlated, but diversification is still present."
    else:
        concentration_risk = "Low"
        explanation = "Average correlation is moderate to low, suggesting stronger diversification."

    return {
        "Correlation Matrix": corr,
        "Pair Correlations": pair_df,
        "Average Correlation": avg_correlation,
        "Highest Correlation Pair": highest_pair["Pair"] if highest_pair is not None else None,
        "Highest Correlation": highest_pair["Correlation"] if highest_pair is not None else np.nan,
        "Lowest Correlation Pair": lowest_pair["Pair"] if lowest_pair is not None else None,
        "Lowest Correlation": lowest_pair["Correlation"] if lowest_pair is not None else np.nan,
        "Concentration Risk": concentration_risk,
        "Explanation": explanation
    }


def assign_watchlist_status(row):
    score = row["Intelligence Score"]
    risk = row["Risk Level"]
    confidence = row["Confidence Level"]
    momentum = row["6M Momentum"]
    drawdown = row["Max Drawdown"]

    if score >= 60 and risk == "Low" and confidence == "High":
        return "Attractive"

    if score >= 45 and risk in ["Low", "Medium"] and momentum > 0:
        return "Monitor"

    if risk == "High" or drawdown < -0.45:
        return "High Risk"

    if momentum < 0 and confidence == "Low":
        return "Avoid for now"

    return "Neutral"


def add_watchlist_status(results):
    enriched = results.copy()
    enriched["Watchlist Status"] = enriched.apply(assign_watchlist_status, axis=1)
    return enriched


def generate_portfolio_summary(portfolio_metrics, portfolio_stress, correlation_summary):
    worst_stress = portfolio_stress.sort_values(
        "Estimated Portfolio Move",
        ascending=True
    ).iloc[0]

    return (
        f"The portfolio has an annualized return of {portfolio_metrics['Annual Return']:.2%}, "
        f"annualized volatility of {portfolio_metrics['Volatility']:.2%}, "
        f"and a Sharpe ratio of {portfolio_metrics['Sharpe Ratio']:.2f}. "
        f"The maximum drawdown over the tested period is {portfolio_metrics['Max Drawdown']:.2%}. "
        f"Under a {worst_stress['Market Shock']:.0%} market shock, the estimated portfolio move is "
        f"{worst_stress['Estimated Portfolio Move']:.2%}, with "
        f"{worst_stress['Largest Downside Contributor']} as the largest downside contributor. "
        f"Correlation concentration risk is classified as {correlation_summary['Concentration Risk'].lower()}. "
        f"{correlation_summary['Explanation']}"
    )
