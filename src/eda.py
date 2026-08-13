"""Create concise exploratory plots for the report."""
import matplotlib.pyplot as plt
import seaborn as sns


def create_eda_plots(df, ticker: str, output_dir) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    axes[0].plot(df.index, df["Close"], label="Close", color="#1769aa")
    axes[0].plot(df.index, df["Close"].rolling(20).mean(), label="20-day SMA", color="#f57c00")
    axes[0].set_title(f"{ticker}: Closing Price and Moving Average"); axes[0].legend()
    axes[1].bar(df.index, df["Volume"], color="#78909c")
    axes[1].set_title("Trading Volume")
    fig.tight_layout(); fig.savefig(output_dir / "eda_price_volume.png", dpi=160); plt.close(fig)

    returns = df["Close"].pct_change().dropna()
    plt.figure(figsize=(9, 5)); sns.histplot(returns, bins=50, kde=True, color="#00897b")
    plt.title(f"{ticker}: Daily Return Distribution"); plt.xlabel("Daily return")
    plt.tight_layout(); plt.savefig(output_dir / "eda_returns.png", dpi=160); plt.close()
