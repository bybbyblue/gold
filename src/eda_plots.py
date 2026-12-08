"""
Generate publication-quality EDA figures for the Thai Gold Price Forecasting project.

Input:  data/processed/gold_features.csv
Output: reports/figures/01_gold_price_regimes.png
        reports/figures/02_thai_fair_value_premium.png
        reports/figures/03_return_distribution.png
        reports/figures/04_correlation_heatmap.png
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "gold_features.csv"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"

# Global styling for clean, resume-ready charts
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.framealpha": 0.9,
})

ERAS = [
    ("2006–2013\nGFC & Peak", "2006-07-31", "2013-12-31", "#e8f1fa"),
    ("2014–2019\nSideways", "2014-01-01", "2019-12-31", "#f4f6f8"),
    ("2020–2023\nCOVID & Inflation", "2020-01-01", "2023-12-31", "#fef6e4"),
    ("2024–2026\nBull Surge", "2024-01-01", "2026-11-06", "#fdecea"),
]


def plot_price_and_regimes(df: pd.DataFrame) -> None:
    """Figure 1: 20-year Thai gold price across 4 market eras + volatility & revision count."""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(13, 7.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.1]}
    )

    # Shaded eras
    for label, start, end, color in ERAS:
        s_dt, e_dt = pd.Timestamp(start), pd.Timestamp(end)
        ax1.axvspan(s_dt, e_dt, color=color, alpha=0.85, zorder=0)
        ax2.axvspan(s_dt, e_dt, color=color, alpha=0.85, zorder=0)
        mid = s_dt + (e_dt - s_dt) / 2
        ax1.text(
            mid, 92500, label, ha="center", va="top", fontsize=9.2,
            fontweight="bold", color="#333333",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cccccc", alpha=0.9),
        )

    # Top panel: Close price + 200D MA
    ma200 = df["close_bar_sell"].rolling(200).mean()
    ax1.plot(df["trade_date"], df["close_bar_sell"], color="#b8860b", lw=1.4, label="Thai 96.5% Gold Bar Sell (Close)")
    ax1.plot(df["trade_date"], ma200, color="#1f4e79", lw=1.1, ls="--", alpha=0.85, label="200-Day Moving Average")

    # Annotate All-Time High close
    ath_idx = df["close_bar_sell"].idxmax()
    ath_dt, ath_val = df.loc[ath_idx, "trade_date"], df.loc[ath_idx, "close_bar_sell"]
    ax1.scatter([ath_dt], [ath_val], color="#c0392b", s=45, zorder=5)
    ax1.annotate(
        f"ATH Close: {ath_val:,.0f} THB\n({ath_dt.strftime('%Y-%m-%d')})",
        xy=(ath_dt, ath_val),
        xytext=(ath_dt - pd.Timedelta(days=1550), 66000),
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.2, connectionstyle="arc3,rad=-0.12"),
        fontsize=9, fontweight="bold", color="#c0392b",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#c0392b", alpha=0.95),
    )

    ax1.set_title("Thai 96.5% Gold Bar Daily Closing Price & Market Regimes (2006–2026)")
    ax1.set_ylabel("Price (THB / 1 Baht Weight)")
    ax1.set_ylim(5000, 96500)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax1.legend(loc="center left", bbox_to_anchor=(0.01, 0.72))

    # Bottom panel: 20D Annualized Volatility vs 20D Avg GTA Revision Count
    ann_vol = df["thai_vol_20d"] * np.sqrt(252) * 100.0
    rev_ma20 = df["revision_count"].rolling(20).mean()

    l1 = ax2.plot(df["trade_date"], ann_vol, color="#2c3e50", lw=1.1, label="20D Annualized Volatility (%)")
    ax2.set_ylabel("Annualized Vol (%)", color="#2c3e50")
    ax2.tick_params(axis="y", labelcolor="#2c3e50")
    ax2.set_ylim(0, ann_vol.quantile(0.995) * 1.25)

    ax2_r = ax2.twinx()
    l2 = ax2_r.plot(df["trade_date"], rev_ma20, color="#d35400", lw=1.1, alpha=0.85, label="20D Avg GTA Revisions/Day")
    ax2_r.set_ylabel("Avg Revisions / Day", color="#d35400")
    ax2_r.tick_params(axis="y", labelcolor="#d35400")
    ax2_r.grid(False)

    lines = l1 + l2
    ax2.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=9)
    ax2.set_title("Volatility Regime & GTA Daily Revision Activity")
    ax2.xaxis.set_major_locator(mdates.YearLocator(2))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax2.set_xlabel("Date")

    plt.tight_layout()
    out = FIG_DIR / "01_gold_price_regimes.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out}")


def plot_fair_value_and_premium(df: pd.DataFrame) -> None:
    """Figure 2: Actual Thai gold price vs Theoretical Fair Value & Premium/Discount drift."""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(13, 7.2), sharex=True, gridspec_kw={"height_ratios": [1.4, 1.2]}
    )

    ax1.plot(df["trade_date"], df["close_bar_sell"], color="#b8860b", lw=1.4, label="Actual Thai Gold Close (THB)")
    ax1.plot(
        df["trade_date"], df["fair_value_thb"], color="#2980b9", lw=1.1, ls="--", alpha=0.85,
        label="Theoretical Fair Value (0.473 × GC=F × USD/THB, lagged t−1)",
    )
    ax1.set_title("Actual Thai Gold Price vs. Global Theoretical Fair Value (Leak-Free Lag t−1)")
    ax1.set_ylabel("Price (THB)")
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax1.legend(loc="upper left")

    prem_pct = df["thai_premium_pct"] * 100.0
    prem_ma60 = prem_pct.rolling(60).mean()

    ax2.fill_between(
        df["trade_date"], prem_pct, 0, where=(prem_pct >= 0),
        color="#27ae60", alpha=0.22, interpolate=True, label="Domestic Premium (> 0%)"
    )
    ax2.fill_between(
        df["trade_date"], prem_pct, 0, where=(prem_pct < 0),
        color="#c0392b", alpha=0.22, interpolate=True, label="Domestic Discount (< 0%)"
    )
    ax2.plot(df["trade_date"], prem_ma60, color="#1f2d3d", lw=1.5, label="60-Day Rolling Mean Premium (%)")
    ax2.axhline(0, color="#555555", lw=1.0, ls=":")

    ax2.set_title("Thai Gold Premium / Discount Structural Drift (Why 20D Z-Score Is Engineered)")
    ax2.set_ylabel("Premium / Discount (%)")
    ax2.set_ylim(-6, 9)
    ax2.annotate(
        "2007–2008 BOT Capital Controls\n(Offshore vs Onshore THB split,\npeak +15.6%)",
        xy=(pd.Timestamp("2007-10-01"), 8.6),
        xytext=(pd.Timestamp("2009-09-01"), 5.2),
        arrowprops=dict(arrowstyle="->", color="#1f2d3d", lw=1.1),
        fontsize=8.5, color="#1f2d3d",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#aaaaaa", alpha=0.92),
    )
    ax2.xaxis.set_major_locator(mdates.YearLocator(2))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax2.set_xlabel("Date")
    ax2.legend(loc="upper right", fontsize=9)

    plt.tight_layout()
    out = FIG_DIR / "02_thai_fair_value_premium.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out}")


def plot_return_distribution(df: pd.DataFrame) -> None:
    """Figure 3: Next-day return histogram (fat tails + zero-tick spike) & volatility across eras."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    rets = df["target_pct_ret"] * 100.0
    mean_r, std_r = rets.mean(), rets.std()
    skew_r, kurt_r = rets.skew(), rets.kurt()  # excess kurtosis
    zero_pct = (rets == 0).mean() * 100.0

    # Clip display range to [-5%, +5%] for readable histogram while keeping full stats
    sns.histplot(rets.clip(-5, 5), bins=80, stat="density", color="#d4a017", alpha=0.55, edgecolor="white", lw=0.4, ax=ax1, label="Actual Next-Day Return")
    sns.kdeplot(rets.clip(-5, 5), color="#7d5a00", lw=1.6, ax=ax1, label="KDE")

    # Overlay Normal distribution with same mean & std
    x_grid = np.linspace(-5, 5, 400)
    norm_pdf = (1.0 / (std_r * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x_grid - mean_r) / std_r) ** 2)
    ax1.plot(x_grid, norm_pdf, color="#c0392b", lw=1.4, ls="--", label="Normal Dist. (same μ, σ)")

    stats_text = (
        f"N = {len(rets):,}\n"
        f"Mean = {mean_r:+.4f}%\n"
        f"Std = {std_r:.3f}%\n"
        f"Skew = {skew_r:+.2f}\n"
        f"Excess Kurt = {kurt_r:.1f}\n"
        f"Exact 0% Days = {zero_pct:.1f}%"
    )
    ax1.text(
        0.03, 0.95, stats_text, transform=ax1.transAxes, va="top", ha="left", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#bbbbbb", alpha=0.92),
    )
    ax1.set_title("Next-Day Return Distribution (Fat Tails & 50-THB Tick Spike)")
    ax1.set_xlabel("Next-Day Return (%)  [clipped to ±5% for display]")
    ax1.set_ylabel("Density")
    ax1.legend(loc="upper right", fontsize=8.8)

    # Right panel: Era comparison of Daily Return Volatility & Up-Day Ratio
    era_stats = []
    for label, start, end, _ in ERAS:
        sub = df[(df["trade_date"] >= start) & (df["trade_date"] <= end)]
        era_stats.append({
            "Era": label.replace("\n", " "),
            "Daily Std (%)": sub["target_pct_ret"].std() * 100.0,
            "Up Days (%)": sub["target_direction"].mean() * 100.0,
            "Zero Days (%)": (sub["target_pct_ret"] == 0).mean() * 100.0,
        })
    edf = pd.DataFrame(era_stats)

    x = np.arange(len(edf))
    bars = ax2.bar(x, edf["Daily Std (%)"], width=0.55, color=["#5b8ec9", "#8fa3b0", "#e69f00", "#c0392b"], alpha=0.88)
    for bar, row in zip(bars, edf.itertuples()):
        ax2.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.03,
            f"σ={bar.get_height():.2f}%\nUp:{row._3:.1f}%\n0%:{row._4:.1f}%",
            ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#222222",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels([e[0] for e in ERAS], fontsize=9)
    ax2.set_ylim(0, edf["Daily Std (%)"].max() * 1.38)
    ax2.set_ylabel("Daily Return Std (%)")
    ax2.set_title("Return Volatility, Up-Day % & Zero-Tick % by Era")

    plt.tight_layout()
    out = FIG_DIR / "03_return_distribution.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out}")


def plot_correlations(df: pd.DataFrame) -> None:
    """Figure 4: Top 15 feature correlations with target + clean core feature heatmap."""
    meta_cols = {
        "trade_date", "open_bar_sell", "high_bar_sell", "low_bar_sell",
        "close_bar_sell", "revision_count", "fair_value_thb",
        "target_next_date", "target_next_close", "target_log_ret",
        "target_pct_ret", "target_direction",
    }
    feature_cols = [c for c in df.columns if c not in meta_cols]

    corrs = df[feature_cols].corrwith(df["target_log_ret"]).dropna()
    top15 = corrs.reindex(corrs.abs().sort_values(ascending=False).head(15).index)[::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.5), gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Left: Top 15 correlation bar chart
    colors = ["#27ae60" if v > 0 else "#c0392b" for v in top15.values]
    bars = ax1.barh(top15.index, top15.values, color=colors, alpha=0.85, edgecolor="none")
    ax1.axvline(0, color="#333333", lw=0.9)
    for bar, val in zip(bars, top15.values):
        offset = 0.002 if val >= 0 else -0.002
        ha = "left" if val >= 0 else "right"
        ax1.text(val + offset, bar.get_y() + bar.get_height() / 2, f"{val:+.3f}", va="center", ha=ha, fontsize=8.5)
    ax1.set_xlim(top15.min() - 0.018, top15.max() + 0.018)
    ax1.set_title("Top 15 Features by |Correlation| with Next-Day Return")
    ax1.set_xlabel("Pearson Correlation (r)")

    # Right: Curated heatmap of core non-redundant signals + target
    core_cols = [
        "target_log_ret",
        "thai_close_open_ret",
        "thai_ret_1d",
        "thai_rsi_14",
        "thai_vol_20d",
        "rev_ratio_20d",
        "thai_premium_zscore_20d",
        "gold_fut_ret_1d",
        "usd_thb_ret_1d",
        "dxy_ret_1d",
        "us10y_diff_1d",
        "vix_diff_1d",
        "sp500_ret_1d",
        "silver_ret_1d",
        "wti_ret_1d",
    ]
    corr_mat = df[core_cols].corr()
    mask = np.triu(np.ones_like(corr_mat, dtype=bool), k=1)
    sns.heatmap(
        corr_mat, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
        vmin=-0.8, vmax=0.8, linewidths=0.5, annot_kws={"size": 7.5},
        cbar_kws={"shrink": 0.8}, ax=ax2,
    )
    ax2.set_title("Correlation Matrix: Core Thai Gold & Global Macro Features")
    plt.setp(ax2.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor", fontsize=8.5)
    ax2.tick_params(axis="y", labelsize=8.5)

    plt.tight_layout()
    out = FIG_DIR / "04_correlation_heatmap.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out}")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH, parse_dates=["trade_date", "target_next_date"])
    print(f"[Loaded] {DATA_PATH} ({len(df):,} rows x {df.shape[1]} cols)")

    plot_price_and_regimes(df)
    plot_fair_value_and_premium(df)
    plot_return_distribution(df)
    plot_correlations(df)
    print("\nAll 4 EDA figures generated successfully.")


if __name__ == "__main__":
    main()
