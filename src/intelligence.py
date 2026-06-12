import numpy as np


def clamp(value, low=0, high=100):
    return max(low, min(high, value))


def score_return(row):
    annual_return = row["Annual Return"]

    if annual_return >= 0.40:
        return 25
    if annual_return >= 0.25:
        return 20
    if annual_return >= 0.15:
        return 15
    if annual_return >= 0.05:
        return 10
    if annual_return >= 0:
        return 5
    return 0


def score_momentum(row):
    momentum = row["6M Momentum"]

    if momentum >= 0.30:
        return 25
    if momentum >= 0.15:
        return 20
    if momentum >= 0.05:
        return 15
    if momentum >= 0:
        return 8
    return 0


def score_sharpe(row):
    sharpe = row["Sharpe Ratio"]

    if sharpe >= 1.5:
        return 25
    if sharpe >= 1.0:
        return 20
    if sharpe >= 0.7:
        return 15
    if sharpe >= 0.3:
        return 8
    if sharpe > 0:
        return 4
    return 0


def risk_penalty(row):
    penalty = 0

    volatility = row["Volatility"]
    drawdown = row["Max Drawdown"]
    beta = row["Beta vs Benchmark"]

    if volatility > 0.55:
        penalty += 20
    elif volatility > 0.40:
        penalty += 14
    elif volatility > 0.25:
        penalty += 8

    if drawdown < -0.55:
        penalty += 20
    elif drawdown < -0.40:
        penalty += 14
    elif drawdown < -0.25:
        penalty += 8

    if not np.isnan(beta):
        if beta > 2.0:
            penalty += 12
        elif beta > 1.5:
            penalty += 8
        elif beta > 1.2:
            penalty += 4

    return penalty


def calculate_intelligence_score(row):
    raw_score = (
        score_return(row)
        + score_momentum(row)
        + score_sharpe(row)
        - risk_penalty(row)
    )

    return round(clamp(raw_score), 1)


def classify_risk(row):
    volatility = row["Volatility"]
    drawdown = row["Max Drawdown"]
    beta = row["Beta vs Benchmark"]

    high_beta = False
    if not np.isnan(beta):
        high_beta = beta > 1.7

    if volatility > 0.45 or drawdown < -0.45 or high_beta:
        return "High"
    if volatility > 0.25 or drawdown < -0.30:
        return "Medium"
    return "Low"


def generate_red_flags(row):
    flags = []

    if row["Volatility"] > 0.45:
        flags.append("high volatility")

    if row["Max Drawdown"] < -0.45:
        flags.append("large historical drawdown")

    if row["6M Momentum"] < 0:
        flags.append("negative 6-month momentum")

    if row["Sharpe Ratio"] < 0.5:
        flags.append("weak risk-adjusted performance")

    beta = row["Beta vs Benchmark"]
    if not np.isnan(beta) and beta > 1.7:
        flags.append("high beta versus benchmark")

    if row["1M Momentum"] < 0 and row["3M Momentum"] > 0:
        flags.append("short-term momentum weakening")

    return flags


def confidence_level(row):
    positive_signals = 0
    negative_signals = 0

    if row["6M Momentum"] > 0:
        positive_signals += 1
    else:
        negative_signals += 1

    if row["Sharpe Ratio"] > 1.0:
        positive_signals += 1
    elif row["Sharpe Ratio"] < 0.5:
        negative_signals += 1

    if row["Max Drawdown"] > -0.30:
        positive_signals += 1
    elif row["Max Drawdown"] < -0.45:
        negative_signals += 1

    if row["Volatility"] < 0.25:
        positive_signals += 1
    elif row["Volatility"] > 0.45:
        negative_signals += 1

    if positive_signals >= 3 and negative_signals == 0:
        return "High"
    if positive_signals >= 2 and negative_signals <= 1:
        return "Medium"
    return "Low"


def explain_asset(row):
    ticker = row["Ticker"]
    score = row["Intelligence Score"]
    risk = row["Risk Level"]
    confidence = row["Confidence Level"]
    flags = row["Red Flags"]

    reasons = []

    if row["Annual Return"] > 0.25:
        reasons.append("strong annualized return")
    elif row["Annual Return"] > 0:
        reasons.append("positive annualized return")
    else:
        reasons.append("negative annualized return")

    if row["6M Momentum"] > 0.15:
        reasons.append("strong 6-month momentum")
    elif row["6M Momentum"] > 0:
        reasons.append("positive but moderate 6-month momentum")
    else:
        reasons.append("negative 6-month momentum")

    if row["Sharpe Ratio"] > 1.0:
        reasons.append("strong risk-adjusted performance")
    elif row["Sharpe Ratio"] > 0.5:
        reasons.append("acceptable risk-adjusted performance")
    else:
        reasons.append("weak risk-adjusted performance")

    explanation = (
        f"{ticker} receives an intelligence score of {score}/100 with {risk.lower()} risk "
        f"and {confidence.lower()} confidence. The score is driven by "
        + ", ".join(reasons)
        + "."
    )

    if flags:
        explanation += " Key red flags include " + ", ".join(flags) + "."

    return explanation


def enrich_with_intelligence(results):
    enriched = results.copy()

    enriched["Intelligence Score"] = enriched.apply(calculate_intelligence_score, axis=1)
    enriched["Risk Level"] = enriched.apply(classify_risk, axis=1)
    enriched["Red Flags"] = enriched.apply(generate_red_flags, axis=1)
    enriched["Confidence Level"] = enriched.apply(confidence_level, axis=1)
    enriched["Explanation"] = enriched.apply(explain_asset, axis=1)

    return enriched


def detect_market_regime(results):
    spy = results[results["Ticker"] == "SPY"]
    qqq = results[results["Ticker"] == "QQQ"]

    spy_momentum = spy["6M Momentum"].iloc[0] if len(spy) else np.nan
    qqq_momentum = qqq["6M Momentum"].iloc[0] if len(qqq) else np.nan
    avg_volatility = results["Volatility"].mean()
    avg_momentum = results["6M Momentum"].mean()
    high_risk_count = (results["Volatility"] > 0.40).sum()
    negative_momentum_count = (results["6M Momentum"] < 0).sum()

    if spy_momentum > 0 and qqq_momentum > 0 and avg_momentum > 0 and avg_volatility < 0.30:
        regime = "Risk-on"
        explanation = "Broad market momentum is positive and average volatility is controlled."
    elif negative_momentum_count >= len(results) / 2:
        regime = "Risk-off"
        explanation = "A large share of assets have negative 6-month momentum."
    elif avg_volatility > 0.40 or high_risk_count >= len(results) / 2:
        regime = "High-volatility"
        explanation = "Volatility is elevated across the asset universe."
    elif spy_momentum > 0 and qqq_momentum > 0 and negative_momentum_count > 0:
        regime = "Mixed"
        explanation = "Major indices remain constructive, but several individual assets show weakness."
    else:
        regime = "Defensive"
        explanation = "Signals are not broadly positive and risk conditions require caution."

    return {
        "Regime": regime,
        "Explanation": explanation,
        "Average Volatility": avg_volatility,
        "Average 6M Momentum": avg_momentum,
        "Negative Momentum Count": int(negative_momentum_count),
        "High Risk Count": int(high_risk_count)
    }


def investment_committee_summary(results):
    ranked_score = results.sort_values("Intelligence Score", ascending=False)
    ranked_sharpe = results.sort_values("Sharpe Ratio", ascending=False)
    ranked_momentum = results.sort_values("6M Momentum", ascending=False)
    ranked_risk = results.sort_values("Volatility", ascending=True)
    ranked_drawdown = results.sort_values("Max Drawdown", ascending=True)

    best_score = ranked_score.iloc[0]
    best_sharpe = ranked_sharpe.iloc[0]
    best_momentum = ranked_momentum.iloc[0]
    lowest_risk = ranked_risk.iloc[0]
    highest_drawdown_risk = ranked_drawdown.iloc[0]

    return {
        "Most Attractive Asset": best_score["Ticker"],
        "Best Risk-Adjusted Asset": best_sharpe["Ticker"],
        "Strongest Momentum Asset": best_momentum["Ticker"],
        "Lowest Volatility Asset": lowest_risk["Ticker"],
        "Highest Downside Risk": highest_drawdown_risk["Ticker"],
        "Summary": (
            f"{best_score['Ticker']} ranks highest by overall intelligence score. "
            f"{best_sharpe['Ticker']} has the best Sharpe ratio, while "
            f"{best_momentum['Ticker']} shows the strongest 6-month momentum. "
            f"{highest_drawdown_risk['Ticker']} should be monitored closely due to downside risk."
        )
    }
