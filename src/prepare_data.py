"""
Data Cleaning, Timezone Alignment, Feature Engineering, and EDA Summary
for Thai 96.5% Gold Bar Price Forecasting.

Input:  data/raw/goldola-gta-daily.csv + Yahoo Finance CSV files
Output: data/processed/gold_features.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_PATH = PROCESSED_DIR / "gold_features.csv"

# Conversion factor: 1 baht weight of 96.5% gold = 15.244g, 1 troy oz = 31.1035g
THAI_GOLD_FACTOR = (15.244 / 31.1035) * 0.965  # ~0.4729519

YAHOO_FILES = {
    "gold_fut": "gold_futures.csv",
    "usd_thb": "usd_thb.csv",
    "dxy": "dxy.csv",
    "us10y": "us10y.csv",
    "vix": "vix.csv",
    "sp500": "sp500.csv",
    "wti": "wti_oil.csv",
    "silver": "silver.csv",
    "gld": "gld_etf.csv",
}


def compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    """Compute Wilder-style exponential RSI bounded in [0, 100]."""
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def load_and_clean_thai_gold(csv_path: Path) -> pd.DataFrame:
    """Load Thai GTA daily gold bar sell prices, clean anomalies, and filter Mon-Fri."""
    df = pd.read_csv(csv_path)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df = df.sort_values("trade_date").drop_duplicates(subset=["trade_date"]).reset_index(drop=True)

    raw_rows = len(df)
    weekend_mask = df["trade_date"].dt.day_of_week >= 5
    n_weekends = int(weekend_mask.sum())

    # Filter to Monday-Friday to align consistently with global markets
    # (This also excludes the confirmed Saturday typo on 2008-08-30)
    df = df.loc[~weekend_mask].copy().reset_index(drop=True)

    # Fix confirmed intraday low typo on 2008-10-03 (low=12,500 vs open=13,650 / close=13,750)
    # Rule-based check: single-day lower wick > 5% below min(open, close)
    body_low = np.minimum(df["open_bar_sell"], df["close_bar_sell"])
    wick_drop_pct = (body_low - df["low_bar_sell"]) / df["open_bar_sell"]
    typo_mask = wick_drop_pct > 0.05
    if typo_mask.any():
        for idx in df.index[typo_mask]:
            dt_str = df.loc[idx, "trade_date"].strftime("%Y-%m-%d")
            old_low = df.loc[idx, "low_bar_sell"]
            new_low = body_low.loc[idx]
            print(f"[Clean] Fixed intraday low anomaly on {dt_str}: {old_low:.0f} -> {new_low:.0f} THB")
        df.loc[typo_mask, "low_bar_sell"] = body_low.loc[typo_mask]

    print(
        f"[Thai Gold] Loaded {raw_rows:,} rows -> kept {len(df):,} Mon-Fri rows "
        f"(dropped {n_weekends:,} Sat/Sun rows)"
    )
    return df


def load_and_clean_yahoo_series(name: str, csv_path: Path) -> pd.DataFrame:
    """Load a single Yahoo Finance CSV, clean non-positive prices, and compute series features."""
    df = pd.read_csv(csv_path)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").drop_duplicates(subset=["Date"]).reset_index(drop=True)

    close = pd.to_numeric(df["Close"], errors="coerce")

    # Handle negative/zero prices (e.g., WTI Crude Oil -37.63 on 2020-04-20)
    non_pos_mask = close <= 0
    if non_pos_mask.any():
        bad_dates = df.loc[non_pos_mask, "Date"].dt.strftime("%Y-%m-%d").tolist()
        print(f"[Clean] Replaced {int(non_pos_mask.sum())} non-positive Close in '{name}' ({bad_dates}) via ffill")
        close = close.mask(non_pos_mask).ffill()

    out = pd.DataFrame({"yahoo_date": df["Date"], f"{name}_close": close})

    # Compute series-specific stationary features on its own native trading calendar
    if name in {"us10y", "vix"}:
        # Rates / volatility indices: use level and point differences instead of % returns
        out[f"{name}_diff_1d"] = close.diff(1)
        out[f"{name}_diff_5d"] = close.diff(5)
        if name == "vix":
            out["vix_ratio_20d"] = close / close.rolling(20).mean() - 1.0
    else:
        log_ret = np.log(close / close.shift(1))
        out[f"{name}_ret_1d"] = log_ret
        out[f"{name}_ret_5d"] = np.log(close / close.shift(5))
        if name in {"gold_fut", "usd_thb"}:
            out[f"{name}_ret_20d"] = np.log(close / close.shift(20))
            out[f"{name}_vol_20d"] = log_ret.rolling(20).std()

    if name == "gld" and "Volume" in df.columns:
        vol = pd.to_numeric(df["Volume"], errors="coerce").replace(0, np.nan)
        out["gld_vol_ratio_20d"] = vol / vol.rolling(20).mean()

    return out


def merge_leak_free(thai_df: pd.DataFrame, yahoo_frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Join each Yahoo Finance series onto Thai trading dates with strict backward asof join
    (allow_exact_matches=False -> yahoo_date < trade_date).

    Why: Thai GTA closes ~17:00 Asia/Bangkok time on day t, BEFORE US markets close
    (~04:00-05:00 Bangkok time on day t+1). Requiring yahoo_date < trade_date guarantees
    zero look-ahead bias across all global markets and handles mismatched holidays via
    implicit forward-fill without ever looking ahead.
    """
    merged = thai_df.sort_values("trade_date").copy()

    for name, ydf in yahoo_frames.items():
        ydf_sorted = ydf.sort_values("yahoo_date").rename(columns={"yahoo_date": f"{name}_date"})
        merged = pd.merge_asof(
            merged,
            ydf_sorted,
            left_on="trade_date",
            right_on=f"{name}_date",
            direction="backward",
            allow_exact_matches=False,
        )
        # Strict leakage assertion
        valid = merged[f"{name}_date"].notna()
        assert (merged.loc[valid, f"{name}_date"] < merged.loc[valid, "trade_date"]).all(), (
            f"Leakage detected in {name}: found yahoo_date >= trade_date!"
        )
        merged = merged.drop(columns=[f"{name}_date"])

    print("[Merge] Strict leak-free merge_asof (yahoo_date < trade_date) verified for all 9 series.")
    return merged


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create Thai gold technicals, microstructure, macro cross-asset features, and targets."""
    df = df.copy()
    close = df["close_bar_sell"]
    open_ = df["open_bar_sell"]
    high = df["high_bar_sell"]
    low = df["low_bar_sell"]

    # --- 1. Thai Gold Returns, Lags, Momentum & Volatility (known at close of day t) ---
    thai_ret = np.log(close / close.shift(1))
    df["thai_ret_1d"] = thai_ret
    for lag in [2, 3, 5, 10, 20]:
        df[f"thai_ret_lag_{lag}d"] = thai_ret.shift(lag - 1)

    df["thai_cum_ret_5d"] = np.log(close / close.shift(5))
    df["thai_cum_ret_20d"] = np.log(close / close.shift(20))
    df["thai_cum_ret_60d"] = np.log(close / close.shift(60))

    df["thai_close_to_ma5"] = close / close.rolling(5).mean() - 1.0
    df["thai_close_to_ma20"] = close / close.rolling(20).mean() - 1.0
    df["thai_close_to_ma60"] = close / close.rolling(60).mean() - 1.0

    df["thai_vol_5d"] = thai_ret.rolling(5).std()
    df["thai_vol_20d"] = thai_ret.rolling(20).std()
    df["thai_rsi_14"] = compute_rsi(close, window=14)

    # --- 2. Thai Gold Intraday & GTA Microstructure ---
    df["thai_intraday_range"] = (high - low) / open_
    df["thai_close_open_ret"] = (close - open_) / open_
    df["thai_overnight_gap"] = (open_ - close.shift(1)) / close.shift(1)

    # Normalize revision_count against 20-day rolling mean to stay stationary across regimes
    rev = df["revision_count"].astype(float)
    df["rev_log"] = np.log1p(rev)
    df["rev_ratio_20d"] = rev / rev.rolling(20).mean()

    # --- 3. Thai Gold Fair Value & Premium/Discount (Domain-Specific Signal) ---
    df["fair_value_thb"] = df["gold_fut_close"] * df["usd_thb_close"] * THAI_GOLD_FACTOR
    df["thai_premium_pct"] = (close - df["fair_value_thb"]) / df["fair_value_thb"]
    prem_mean_20 = df["thai_premium_pct"].rolling(20).mean()
    prem_std_20 = df["thai_premium_pct"].rolling(20).std().replace(0, np.nan)
    df["thai_premium_zscore_20d"] = (df["thai_premium_pct"] - prem_mean_20) / prem_std_20

    # --- 4. Cross-Asset Ratios ---
    df["gold_silver_ratio"] = df["gold_fut_close"] / df["silver_close"]
    df["gold_silver_ratio_ret_5d"] = np.log(
        df["gold_silver_ratio"] / df["gold_silver_ratio"].shift(5)
    )

    # --- 5. Calendar Features (known in advance at day t) ---
    df["day_of_week"] = df["trade_date"].dt.day_of_week
    df["month"] = df["trade_date"].dt.month
    df["days_since_prev_trade"] = df["trade_date"].diff().dt.days
    df["days_to_next_trade"] = df["trade_date"].shift(-1).sub(df["trade_date"]).dt.days

    # --- 6. Targets (Next Trading Day t+1) ---
    df["target_next_date"] = df["trade_date"].shift(-1)
    df["target_next_close"] = close.shift(-1)
    df["target_log_ret"] = np.log(df["target_next_close"] / close)
    df["target_pct_ret"] = (df["target_next_close"] - close) / close
    df["target_direction"] = (df["target_next_close"] > close).astype("Int64")

    # Drop raw non-stationary Yahoo close levels (keep us10y_close & vix_close as bounded/rate levels)
    df = df.rename(columns={"us10y_close": "us10y_level", "vix_close": "vix_level"})
    drop_raw_levels = [
        "gold_fut_close",
        "usd_thb_close",
        "dxy_close",
        "sp500_close",
        "wti_close",
        "silver_close",
        "gld_close",
    ]
    df = df.drop(columns=drop_raw_levels)

    # Drop warm-up rows (first ~60 days for 60d rolling windows) and last row (no t+1 target)
    before_drop = len(df)
    df = df.dropna().reset_index(drop=True)
    print(f"[Features] Built {df.shape[1]} columns; dropped {before_drop - len(df)} warm-up/tail rows -> {len(df):,} ready rows.")
    return df


def run_eda_summary(df: pd.DataFrame) -> None:
    """Print concise numerical EDA report to guide modeling decisions."""
    meta_cols = {
        "trade_date",
        "open_bar_sell",
        "high_bar_sell",
        "low_bar_sell",
        "close_bar_sell",
        "revision_count",
        "fair_value_thb",
        "target_next_date",
        "target_next_close",
        "target_log_ret",
        "target_pct_ret",
        "target_direction",
    }
    feature_cols = [c for c in df.columns if c not in meta_cols]

    print("\n" + "=" * 72)
    print("EDA SUMMARY (PROCESSED MODEL-READY DATASET)")
    print("=" * 72)
    print(f"Rows: {len(df):,} | Features: {len(feature_cols)}")
    print(f"Date range: {df['trade_date'].min().strftime('%Y-%m-%d')} -> {df['trade_date'].max().strftime('%Y-%m-%d')}")
    print(f"Total missing values: {int(df.isna().sum().sum())}")

    # Target stats
    t_ret = df["target_pct_ret"] * 100.0
    dir_counts = df["target_direction"].value_counts().to_dict()
    up_pct = df["target_direction"].mean() * 100.0
    zero_ret_pct = (df["target_pct_ret"] == 0).mean() * 100.0
    print("\n--- Target Distribution (Next-Day Return) ---")
    print(
        f"Mean: {t_ret.mean():+.4f}% | Std: {t_ret.std():.4f}% | "
        f"Min: {t_ret.min():+.2f}% | Median: {t_ret.median():+.4f}% | Max: {t_ret.max():+.2f}%"
    )
    print(f"Direction Up (>0): {up_pct:.2f}% | Flat/Down (<=0): {100 - up_pct:.2f}% (of which exact 0%: {zero_ret_pct:.2f}%)")
    print(f"Class counts (target_direction): {dir_counts}")

    # Regime breakdown (helps plan chronological train/val/test splits)
    print("\n--- Regime Breakdown by Era ---")
    bins = [
        ("2006-2013 (Early/GFC/Peak)", "2006-01-01", "2013-12-31"),
        ("2014-2019 (Sideways)", "2014-01-01", "2019-12-31"),
        ("2020-2023 (COVID/Inflation)", "2020-01-01", "2023-12-31"),
        ("2024-2026 (Bull Surge)", "2024-01-01", "2026-12-31"),
    ]
    print(f"{'Era':28s} | {'Rows':5s} | {'CloseRange (THB)':18s} | {'DailyStd(%)':11s} | {'Up(%)':6s} | {'PremMean(%)':11s}")
    for label, start, end in bins:
        sub = df[(df["trade_date"] >= start) & (df["trade_date"] <= end)]
        c_range = f"{sub['close_bar_sell'].min():,.0f}-{sub['close_bar_sell'].max():,.0f}"
        std_pct = sub["target_pct_ret"].std() * 100.0
        up_r = sub["target_direction"].mean() * 100.0
        prem = sub["thai_premium_pct"].mean() * 100.0
        print(f"{label:28s} | {len(sub):5d} | {c_range:18s} | {std_pct:11.3f} | {up_r:6.2f} | {prem:+11.3f}")

    # Feature correlations with target_log_ret
    corrs = df[feature_cols].corrwith(df["target_log_ret"]).dropna()
    top_corr = corrs.reindex(corrs.abs().sort_values(ascending=False).index)
    print("\n--- Top 12 Features by |Correlation| with target_log_ret ---")
    for feat, val in top_corr.head(12).items():
        print(f"  {feat:28s}: {val:+.4f}")

    # Check high collinearity among features (|r| > 0.85)
    corr_mat = df[feature_cols].corr().abs()
    high_pairs = []
    cols = list(corr_mat.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            v = corr_mat.iloc[i, j]
            if v > 0.85:
                high_pairs.append((v, cols[i], cols[j]))
    high_pairs.sort(reverse=True)
    print(f"\n--- Highly Correlated Feature Pairs (|r| > 0.85): {len(high_pairs)} pairs ---")
    for v, c1, c2 in high_pairs[:10]:
        print(f"  {c1} <-> {c2}: r = {v:.3f}")


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    thai_df = load_and_clean_thai_gold(RAW_DIR / "goldola-gta-daily.csv")
    yahoo_frames = {
        name: load_and_clean_yahoo_series(name, RAW_DIR / fname)
        for name, fname in YAHOO_FILES.items()
    }

    merged = merge_leak_free(thai_df, yahoo_frames)
    featured = build_features(merged)

    # Save with ISO date formatting
    save_df = featured.copy()
    save_df["trade_date"] = save_df["trade_date"].dt.strftime("%Y-%m-%d")
    save_df["target_next_date"] = save_df["target_next_date"].dt.strftime("%Y-%m-%d")
    save_df.to_csv(OUTPUT_PATH, index=False)
    print(f"\n[Saved] {OUTPUT_PATH} ({len(save_df):,} rows x {save_df.shape[1]} cols)")

    run_eda_summary(featured)


if __name__ == "__main__":
    main()
