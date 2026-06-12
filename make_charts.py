import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

Path("charts").mkdir(exist_ok=True)

prices = pd.read_csv("data/prices.csv", index_col=0, parse_dates=True)
metrics = pd.read_csv("data/market_metrics.csv")

normalized = prices / prices.iloc[0]

plt.figure(figsize=(11, 6))
for ticker in normalized.columns:
    plt.plot(normalized.index, normalized[ticker], label=ticker)

plt.title("Normalized Price Performance")
plt.xlabel("Date")
plt.ylabel("Growth of $1")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("charts/normalized_performance.png", dpi=150)
plt.close()

ranked_sharpe = metrics.sort_values("Sharpe Ratio", ascending=False)

plt.figure(figsize=(10, 6))
plt.bar(ranked_sharpe["Ticker"], ranked_sharpe["Sharpe Ratio"])
plt.title("Sharpe Ratio by Asset")
plt.xlabel("Ticker")
plt.ylabel("Sharpe Ratio")
plt.grid(axis="y")
plt.tight_layout()
plt.savefig("charts/sharpe_ranking.png", dpi=150)
plt.close()

ranked_momentum = metrics.sort_values("6M Momentum", ascending=False)

plt.figure(figsize=(10, 6))
plt.bar(ranked_momentum["Ticker"], ranked_momentum["6M Momentum"])
plt.title("6-Month Momentum by Asset")
plt.xlabel("Ticker")
plt.ylabel("6-Month Momentum")
plt.grid(axis="y")
plt.tight_layout()
plt.savefig("charts/momentum_ranking.png", dpi=150)
plt.close()

ranked_drawdown = metrics.sort_values("Max Drawdown", ascending=True)

plt.figure(figsize=(10, 6))
plt.bar(ranked_drawdown["Ticker"], ranked_drawdown["Max Drawdown"])
plt.title("Maximum Drawdown by Asset")
plt.xlabel("Ticker")
plt.ylabel("Max Drawdown")
plt.grid(axis="y")
plt.tight_layout()
plt.savefig("charts/drawdown_ranking.png", dpi=150)
plt.close()

print("Saved charts to charts/")
