"""
Walk-Forward Model Training, Evaluation, SHAP Explainability & Backtest
for Thai 96.5% Gold Bar Daily Price Forecasting.

Models compared (Expanding-Window Quarterly Walk-Forward, 2022-2026):
  1. Naive Persistence Baseline  (pred_log_ret = 0)
  2. Historical Drift Baseline   (pred_log_ret = expanding train mean)
  3. Ridge Regression            (StandardScaler + TimeSeriesSplit alpha selection)
  4. LightGBM Regressor          (regularized shallow trees + chronological early stopping)
  5. Ridge + LightGBM Ensemble   (50/50 blend)

Input:  data/processed/gold_features.csv
Output: data/processed/walk_forward_predictions.csv
        reports/model_metrics.csv
        reports/figures/05_model_comparison.png
        reports/figures/06_shap_feature_importance.png
        reports/figures/07_backtest_strategy.png
"""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
import shap

warnings.filterwarnings("ignore", category=UserWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "gold_features.csv"
PRED_PATH = PROJECT_ROOT / "data" / "processed" / "walk_forward_predictions.csv"
METRICS_PATH = PROJECT_ROOT / "reports" / "model_metrics.csv"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"

WF_START_DATE = "2022-01-01"
RETRAIN_FREQ = "QS"  # Quarterly expanding-window retraining
GTA_SPREAD_THB = 100.0  # Official GTA buy/sell spread (THB per 1 baht weight)

META_COLS = {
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

# Drop redundant collinear / non-stationary features identified during EDA
DROP_FEATURES = {
    "gld_ret_1d",        # r=0.88 with gold_fut_ret_1d (keep gld_vol_ratio_20d)
    "gld_ret_5d",        # r=0.97 with gold_fut_ret_5d
    "thai_premium_pct",  # Non-stationary +15.6% 2007-2008 BOT capital controls drift (keep z-score)
}

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.framealpha": 0.92,
})


def fit_ridge_chronological(X_train: pd.DataFrame, y_train: np.ndarray) -> Pipeline:
    """Select Ridge alpha using chronological TimeSeriesSplit (zero leakage)."""
    alphas = np.logspace(1.5, 5.0, 15)
    tscv = TimeSeriesSplit(n_splits=5)
    best_alpha = alphas[0]
    best_mse = float("inf")

    X_arr = X_train.to_numpy(dtype=float)
    for alpha in alphas:
        fold_mses = []
        for tr_idx, va_idx in tscv.split(X_arr):
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=alpha)),
            ])
            pipe.fit(X_arr[tr_idx], y_train[tr_idx])
            pred = pipe.predict(X_arr[va_idx])
            fold_mses.append(np.mean((y_train[va_idx] - pred) ** 2))
        mean_mse = float(np.mean(fold_mses))
        if mean_mse < best_mse:
            best_mse = mean_mse
            best_alpha = alpha

    final_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=best_alpha)),
    ])
    final_pipe.fit(X_arr, y_train)
    return final_pipe


def fit_lgbm_chronological(X_train: pd.DataFrame, y_train: np.ndarray) -> lgb.LGBMRegressor:
    """Fit conservatively regularized LightGBM with chronological 15% early-stopping split."""
    n = len(X_train)
    split_idx = int(n * 0.85)
    X_tr, y_tr = X_train.iloc[:split_idx], y_train[:split_idx]
    X_va, y_va = X_train.iloc[split_idx:], y_train[split_idx:]

    model = lgb.LGBMRegressor(
        n_estimators=600,
        learning_rate=0.02,
        max_depth=3,
        num_leaves=7,
        min_child_samples=80,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_alpha=1.0,
        reg_lambda=10.0,
        random_state=42,
        n_jobs=1,
        verbose=-1,
    )
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
    )
    return model


def run_walk_forward(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Execute quarterly expanding-window walk-forward validation from WF_START_DATE onward."""
    min_test_dt = pd.Timestamp(WF_START_DATE)
    max_dt = df["trade_date"].max()
    quarter_starts = pd.date_range(start=min_test_dt, end=max_dt + pd.Timedelta(days=1), freq=RETRAIN_FREQ)

    fold_frames = []
    print(f"[Walk-Forward] Starting expanding-window evaluation ({len(quarter_starts)} quarterly folds)...")

    for i, q_start in enumerate(quarter_starts):
        q_end = quarter_starts[i + 1] if i + 1 < len(quarter_starts) else max_dt + pd.Timedelta(days=1)
        train_mask = df["trade_date"] < q_start
        test_mask = (df["trade_date"] >= q_start) & (df["trade_date"] < q_end)

        if test_mask.sum() == 0:
            continue

        train_df = df.loc[train_mask]
        test_df = df.loc[test_mask]

        X_train = train_df[feature_cols]
        y_train = train_df["target_log_ret"].to_numpy(dtype=float)
        X_test = test_df[feature_cols]

        # 1. Baselines
        pred_naive = np.zeros(len(test_df), dtype=float)
        pred_drift = np.full(len(test_df), float(np.mean(y_train)), dtype=float)

        # 2. Ridge Regression
        ridge_model = fit_ridge_chronological(X_train, y_train)
        pred_ridge = ridge_model.predict(X_test.to_numpy(dtype=float))

        # 3. LightGBM
        lgbm_model = fit_lgbm_chronological(X_train, y_train)
        pred_lgbm = lgbm_model.predict(X_test)

        # 4. 50/50 Blend Ensemble
        pred_ens = 0.5 * pred_ridge + 0.5 * pred_lgbm

        out = test_df[["trade_date", "target_next_date", "close_bar_sell", "target_next_close", "target_log_ret", "target_pct_ret"]].copy()
        out["fold"] = i + 1
        out["pred_ret_naive"] = pred_naive
        out["pred_ret_drift"] = pred_drift
        out["pred_ret_ridge"] = pred_ridge
        out["pred_ret_lgbm"] = pred_lgbm
        out["pred_ret_ensemble"] = pred_ens

        for m in ["naive", "drift", "ridge", "lgbm", "ensemble"]:
            out[f"pred_close_{m}"] = out["close_bar_sell"] * np.exp(out[f"pred_ret_{m}"])

        fold_frames.append(out)

    preds = pd.concat(fold_frames, ignore_index=True)
    print(f"[Walk-Forward] Completed {len(fold_frames)} folds -> {len(preds):,} out-of-sample trading days.")
    return preds


def evaluate_predictions(preds: pd.DataFrame, period_label: str) -> pd.DataFrame:
    """Compute scale-invariant return metrics, THB price metrics, IC, and directional accuracy."""
    models = [
        ("Naive Persistence", "naive"),
        ("Historical Drift", "drift"),
        ("Ridge Regression", "ridge"),
        ("LightGBM", "lgbm"),
        ("Ensemble (Ridge+LGBM)", "ensemble"),
    ]
    y_ret = preds["target_log_ret"].to_numpy()
    y_close = preds["target_next_close"].to_numpy()
    nonzero = y_ret != 0.0

    rows = []
    for label, key in models:
        p_ret = preds[f"pred_ret_{key}"].to_numpy()
        p_close = preds[f"pred_close_{key}"].to_numpy()

        ret_rmse_bps = float(np.sqrt(np.mean((y_ret - p_ret) ** 2)) * 10000.0)
        ret_mae_bps = float(np.mean(np.abs(y_ret - p_ret)) * 10000.0)
        price_mae = float(np.mean(np.abs(y_close - p_close)))
        price_rmse = float(np.sqrt(np.mean((y_close - p_close) ** 2)))
        price_mape = float(np.mean(np.abs((y_close - p_close) / y_close)) * 100.0)

        if key == "naive":
            dir_acc_nz = np.nan
            ic = np.nan
        else:
            dir_acc_nz = float(np.mean((p_ret[nonzero] > 0) == (y_ret[nonzero] > 0)) * 100.0)
            ic = float(np.corrcoef(p_ret, y_ret)[0, 1]) if np.std(p_ret) > 0 else np.nan

        rows.append({
            "Period": period_label,
            "Model": label,
            "Ret_RMSE_bps": round(ret_rmse_bps, 2),
            "Ret_MAE_bps": round(ret_mae_bps, 2),
            "Price_MAE_THB": round(price_mae, 1),
            "Price_RMSE_THB": round(price_rmse, 1),
            "Price_MAPE_pct": round(price_mape, 4),
            "Dir_Acc_NonZero_pct": round(dir_acc_nz, 2) if not np.isnan(dir_acc_nz) else np.nan,
            "OutOfSample_IC": round(ic, 4) if not np.isnan(ic) else np.nan,
        })

    return pd.DataFrame(rows)


def compute_backtest(preds: pd.DataFrame, model_key: str = "ensemble") -> pd.DataFrame:
    """
    Long-only next-day strategy backtest:
      - Enter/hold Long when pred_ret > 0, else hold Cash (0% return).
      - Compares Gross vs. Net of GTA 100 THB retail bar spread charged on every trade entry/exit
        (50 THB half-spread per one-way switch, i.e., 100 THB per full round-trip).
    """
    bt = preds[["trade_date", "close_bar_sell", "target_next_close", "target_pct_ret"]].copy()
    raw_ret = bt["target_pct_ret"].to_numpy()
    pos = (preds[f"pred_ret_{model_key}"].to_numpy() > 0).astype(float)

    # Half-spread (50 THB / close) on each position change -> 100 THB per round-trip buy+sell
    prev_pos = np.concatenate([[0.0], pos[:-1]])
    switches = np.abs(pos - prev_pos)
    cost_pct = switches * (GTA_SPREAD_THB / 2.0) / bt["close_bar_sell"].to_numpy()

    strat_gross = pos * raw_ret
    strat_net = strat_gross - cost_pct

    bt["pos"] = pos
    bt["switches"] = switches
    bt["eq_bh"] = np.cumprod(1.0 + raw_ret)
    bt["eq_gross"] = np.cumprod(1.0 + strat_gross)
    bt["eq_net"] = np.cumprod(1.0 + strat_net)
    return bt


def summarize_strategy(eq: pd.Series, daily_rets: np.ndarray, label: str) -> dict:
    total_ret = (eq.iloc[-1] - 1.0) * 100.0
    n_years = len(eq) / 252.0
    cagr = (eq.iloc[-1] ** (1.0 / n_years) - 1.0) * 100.0
    ann_vol = float(np.std(daily_rets, ddof=1) * np.sqrt(252) * 100.0)
    sharpe = float((np.mean(daily_rets) / np.std(daily_rets, ddof=1)) * np.sqrt(252)) if np.std(daily_rets) > 0 else 0.0
    roll_max = eq.cummax()
    max_dd = float(((eq / roll_max) - 1.0).min() * 100.0)
    return {
        "Strategy": label,
        "Total_Return_pct": round(total_ret, 1),
        "CAGR_pct": round(cagr, 1),
        "Ann_Vol_pct": round(ann_vol, 1),
        "Sharpe": round(sharpe, 2),
        "Max_Drawdown_pct": round(max_dd, 1),
    }


def plot_model_comparison(preds: pd.DataFrame, metrics_full: pd.DataFrame) -> None:
    """Figure 5: Out-of-sample price tracking (2025-2026 zoom) + model metric comparison."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15, 5.6), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )

    # Left: Zoom into 2025-2026 so predictions vs actuals & error bands are visible
    recent = preds[preds["trade_date"] >= "2025-07-01"].copy()
    ax1.plot(recent["target_next_date"], recent["target_next_close"], color="#222222", lw=1.6, label="Actual Next-Day Close")
    ax1.plot(recent["target_next_date"], recent["pred_close_ensemble"], color="#d35400", lw=1.2, ls="--", alpha=0.9, label="Ensemble Predicted Close")
    err_abs = np.abs(recent["target_next_close"] - recent["pred_close_ensemble"])
    ax1_r = ax1.twinx()
    ax1_r.bar(recent["target_next_date"], err_abs, width=1.8, color="#3498db", alpha=0.22, label="Absolute Error (THB)")
    ax1_r.set_ylabel("Daily |Error| (THB)", color="#2980b9")
    ax1_r.tick_params(axis="y", labelcolor="#2980b9")
    ax1_r.set_ylim(0, err_abs.max() * 2.8)
    ax1_r.grid(False)

    ax1.set_title("Out-of-Sample Next-Day Forecast vs. Actual (Jul 2025 – Nov 2026)")
    ax1.set_ylabel("Thai Gold Close Price (THB)")
    ax1.set_xlabel("Target Date")
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.setp(ax1.get_xticklabels(), rotation=30, ha="right")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.8)

    # Right: Walk-Forward Return RMSE (bps) comparison across all 5 models
    mdf = metrics_full.copy()
    colors = ["#7f8c8d", "#95a5a6", "#2980b9", "#27ae60", "#d35400"]
    bars = ax2.barh(mdf["Model"], mdf["Ret_RMSE_bps"], color=colors, alpha=0.88)
    min_v, max_v = mdf["Ret_RMSE_bps"].min(), mdf["Ret_RMSE_bps"].max()
    pad = max((max_v - min_v) * 1.6, 1.5)
    ax2.set_xlim(max(0, min_v - pad * 0.6), max_v + pad * 0.9)

    for bar, row in zip(bars, mdf.itertuples()):
        da_txt = f" | Dir: {row.Dir_Acc_NonZero_pct:.1f}%" if pd.notna(row.Dir_Acc_NonZero_pct) else ""
        ax2.text(
            bar.get_width() + (max_v - min_v + 1.0) * 0.04,
            bar.get_y() + bar.get_height() / 2,
            f"{row.Ret_RMSE_bps:.2f} bps\n(MAE {row.Price_MAE_THB:.0f} THB{da_txt})",
            va="center", ha="left", fontsize=8.3, fontweight="bold", color="#222222",
        )
    ax2.invert_yaxis()
    ax2.set_xlabel("Out-of-Sample Return RMSE (bps — lower is better)")
    ax2.set_title("Walk-Forward Model Benchmark (2022–2026)")

    plt.tight_layout()
    out = FIG_DIR / "05_model_comparison.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out}")


def plot_shap_summary(df: pd.DataFrame, feature_cols: list[str]) -> None:
    """Figure 6: Out-of-sample SHAP summary plot (train < 2025, explain 2025-2026)."""
    train_df = df[df["trade_date"] < "2025-01-01"]
    test_df = df[df["trade_date"] >= "2025-01-01"]

    model = fit_lgbm_chronological(
        train_df[feature_cols], train_df["target_log_ret"].to_numpy(dtype=float)
    )
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(test_df[feature_cols])

    plt.figure(figsize=(10.5, 6.8))
    shap.summary_plot(
        shap_values,
        test_df[feature_cols],
        max_display=15,
        show=False,
        plot_size=(10.5, 6.8),
    )
    plt.title("LightGBM Out-of-Sample SHAP Feature Impact (2025–2026)", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("SHAP Value (Impact on Predicted Next-Day Log Return)", fontsize=10.5)
    plt.tight_layout()
    out = FIG_DIR / "06_shap_feature_importance.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[Saved] {out}")


def plot_backtest(bt: pd.DataFrame, stats_df: pd.DataFrame, model_label: str) -> None:
    """Figure 7: Out-of-sample equity curves (Buy & Hold vs Gross vs Net of 100 THB GTA Spread)."""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(13, 6.8), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
    )

    ax1.plot(bt["trade_date"], bt["eq_bh"], color="#2c3e50", lw=1.6, label="Buy & Hold Thai Gold")
    ax1.plot(bt["trade_date"], bt["eq_gross"], color="#27ae60", lw=1.5, label=f"{model_label} Long-Only (Gross)")
    ax1.plot(bt["trade_date"], bt["eq_net"], color="#d35400", lw=1.5, ls="--", label=f"{model_label} Long-Only (Net of 100 THB Spread)")
    ax1.axhline(1.0, color="#888888", lw=0.8, ls=":")

    # Clean stats callout box
    lines = ["Strategy Summary (2022–2026):"]
    for row in stats_df.itertuples():
        lines.append(
            f"• {row.Strategy}: {row.Total_Return_pct:+.1f}% | Sharpe {row.Sharpe:.2f} | MaxDD {row.Max_Drawdown_pct:.1f}%"
        )
    ax1.text(
        0.015, 0.96, "\n".join(lines), transform=ax1.transAxes, va="top", ha="left", fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#bbbbbb", alpha=0.93),
    )

    ax1.set_title(f"Out-of-Sample Strategy Backtest: Impact of Realistic 100 THB GTA Retail Spread ({model_label})")
    ax1.set_ylabel("Growth of 1.0 THB Invested")
    ax1.legend(loc="lower right", fontsize=9)

    # Bottom panel: Drawdown comparison
    dd_bh = (bt["eq_bh"] / bt["eq_bh"].cummax() - 1.0) * 100.0
    dd_net = (bt["eq_net"] / bt["eq_net"].cummax() - 1.0) * 100.0
    ax2.fill_between(bt["trade_date"], dd_bh, 0, color="#2c3e50", alpha=0.22, label="Buy & Hold Drawdown (%)")
    ax2.plot(bt["trade_date"], dd_net, color="#d35400", lw=1.2, label=f"{model_label} Net Drawdown (%)")
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Date")
    ax2.xaxis.set_major_locator(mdates.YearLocator(1))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax2.legend(loc="lower left", fontsize=9)

    plt.tight_layout()
    out = FIG_DIR / "07_backtest_strategy.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out}")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH, parse_dates=["trade_date", "target_next_date"])

    feature_cols = [c for c in df.columns if c not in META_COLS and c not in DROP_FEATURES]
    print(f"[Data] Loaded {len(df):,} rows | Using {len(feature_cols)} features (dropped {len(DROP_FEATURES)} redundant/drifting features)")

    # 1. Run quarterly expanding-window walk-forward validation (2022-2026)
    preds = run_walk_forward(df, feature_cols)
    preds.to_csv(PRED_PATH, index=False)
    print(f"[Saved] {PRED_PATH}")

    # 2. Evaluate on Full Walk-Forward (2022-2026) and Bull Surge Era (2024-2026)
    m_full = evaluate_predictions(preds, "2022-2026 (Full WF)")
    m_bull = evaluate_predictions(preds[preds["trade_date"] >= "2024-01-01"], "2024-2026 (Bull Surge)")
    metrics_all = pd.concat([m_full, m_bull], ignore_index=True)
    metrics_all.to_csv(METRICS_PATH, index=False)
    print(f"[Saved] {METRICS_PATH}\n")

    print("=" * 105)
    print("OUT-OF-SAMPLE WALK-FORWARD MODEL BENCHMARK")
    print("=" * 105)
    print(metrics_all.to_string(index=False))

    # 3. Backtest on best non-baseline model (Ensemble)
    bt = compute_backtest(preds, model_key="ensemble")
    raw_ret = bt["target_pct_ret"].to_numpy()
    pos = bt["pos"].to_numpy()
    cost_pct = bt["switches"].to_numpy() * (GTA_SPREAD_THB / 2.0) / bt["close_bar_sell"].to_numpy()

    stats_df = pd.DataFrame([
        summarize_strategy(bt["eq_bh"], raw_ret, "Buy & Hold"),
        summarize_strategy(bt["eq_gross"], pos * raw_ret, "Ensemble Gross"),
        summarize_strategy(bt["eq_net"], pos * raw_ret - cost_pct, "Ensemble Net (100 THB)"),
    ])
    n_trades = int(bt["switches"].sum() / 2)
    pct_in_mkt = float(pos.mean() * 100.0)
    print("\n" + "=" * 85)
    print(f"OUT-OF-SAMPLE BACKTEST (2022-2026) | Time in Market: {pct_in_mkt:.1f}% | Round-Trip Trades: {n_trades}")
    print("=" * 85)
    print(stats_df.to_string(index=False))

    # 4. Generate Figures 05, 06, 07
    plot_model_comparison(preds, m_full)
    plot_shap_summary(df, feature_cols)
    plot_backtest(bt, stats_df, "Ensemble (Ridge+LGBM)")
    print("\nAll modeling, SHAP, and backtest artifacts generated successfully.")


if __name__ == "__main__":
    main()
