import os
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from xgboost import XGBClassifier


CSV_PATHS = [
    "/Users/simonwu/Downloads/Threaded-Bristol-Stock-Exchange/batch_outputs/trades_A_baseline_sched_0-0-0-9-9-0__run01__seed1221893235.csv",
    "/Users/simonwu/Downloads/Threaded-Bristol-Stock-Exchange/batch_outputs/trades_A_baseline_sched_0-0-0-9-9-0__run02__seed495046008.csv",
    "/Users/simonwu/Downloads/Threaded-Bristol-Stock-Exchange/batch_outputs/trades_A_baseline_sched_0-0-0-9-9-0__run03__seed1662890953.csv",
    "/Users/simonwu/Downloads/Threaded-Bristol-Stock-Exchange/batch_outputs/trades_A_baseline_sched_0-0-0-9-9-0__run04__seed641308184.csv",
    "/Users/simonwu/Downloads/Threaded-Bristol-Stock-Exchange/batch_outputs/trades_A_baseline_sched_0-0-0-9-9-0__run05__seed1168985618.csv",
]

ALLOWED_LABELS = {"AA", "GVWY"}  # 2-class


def _to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _safe_nanmean(x) -> float:
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else 0.0


def _safe_nanstd(x) -> float:
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(arr.std()) if arr.size else 0.0


def _entropy_from_prices(prices: np.ndarray, bins: int = 12) -> float:
    prices = prices[np.isfinite(prices)]
    if prices.size < 5:
        return 0.0
    hist, _ = np.histogram(prices, bins=bins)
    p = hist.astype(float)
    p = p[p > 0]
    if p.size == 0:
        return 0.0
    p = p / p.sum()
    return float(-(p * np.log(p)).sum())


def load_trade_tape(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    base = os.path.basename(csv_path)
    df["file_id"] = os.path.splitext(base)[0]

    # normalize labels
    df["aggressor_type"] = df["aggressor_type"].astype(str).str.upper().str.strip()
    df["passive_type"] = df["passive_type"].astype(str).str.upper().str.strip()

    # numeric conversions
    num_cols = [
        "t","price","qty","signed_qty","dt","dprice","logret",
        "roll_mean_price_5","roll_std_price_5",
        "roll_mean_price_20","roll_std_price_20",
        "roll_vol_5","roll_vol_20",
        "roll_imb_5","roll_imb_20",
        "cum_vol","cum_vwap",
    ]
    for c in num_cols:
        if c in df.columns:
            df[c] = _to_num(df[c])

    df["aggressor_side"] = df.get("aggressor_side", "").astype(str).str.upper().str.strip().replace({"NAN": ""})
    return df


def to_trader_events(df: pd.DataFrame) -> pd.DataFrame:
    """Two rows per trade: one for aggressor, one for passive."""
    a = df.copy()
    a["trader_id"] = a["aggressor"].astype(str)
    a["label"] = a["aggressor_type"].astype(str)
    a["role"] = "A"
    a["side"] = a["aggressor_side"].astype(str)
    a["signed_qty_trader"] = a["signed_qty"]

    p = df.copy()
    p["trader_id"] = p["passive"].astype(str)
    p["label"] = p["passive_type"].astype(str)
    p["role"] = "P"
    p["side"] = np.where(df["aggressor_side"] == "B", "S", np.where(df["aggressor_side"] == "S", "B", ""))
    p["signed_qty_trader"] = -p["signed_qty"]

    events = pd.concat([a, p], ignore_index=True)
    events = events[events["label"].isin(ALLOWED_LABELS)].copy()

    keep = [
        "file_id","trader_id","label","role","side",
        "t","price","qty","signed_qty_trader",
        "dt","dprice","logret",
        "roll_mean_price_5","roll_std_price_5",
        "roll_mean_price_20","roll_std_price_20",
        "roll_vol_5","roll_vol_20",
        "roll_imb_5","roll_imb_20",
        "cum_vol","cum_vwap",
    ]
    keep = [c for c in keep if c in events.columns]
    return events[keep].copy()


def build_per_trader_features(events: pd.DataFrame, min_events: int = 1) -> pd.DataFrame:
    """
    Features motivated by definitions:
    - GVWY: quotes at limit -> tends to have more 'mechanical' behavior (less adaptive),
            often closer to market context and lower “strategic” timing patterns.
    - AA: adaptive/learning -> more regime/timing sensitivity (volatility, imbalance, timing).
    We capture this using timing, aggressor ratio, dispersion/entropy, context deviations.
    """
    rows = []
    for (file_id, trader_id), g in events.groupby(["file_id", "trader_id"], sort=False):
        labels = g["label"].dropna().astype(str)
        if labels.empty:
            continue
        label_mode = labels.mode().iloc[0]

        g = g.sort_values("t")
        n = len(g)
        if n < min_events:
            continue

        # role / aggressiveness
        aggr_ratio = float((g["role"] == "A").mean())
        buy_ratio = float((g["side"] == "B").mean())

        # trader own inter-arrival times
        own_dt = g["t"].diff().to_numpy(dtype=float)
        mean_dt_own = float(np.nanmean(own_dt)) if n >= 2 else 0.0
        std_dt_own = float(np.nanstd(own_dt)) if n >= 2 else 0.0
        burstiness = float(std_dt_own / mean_dt_own) if mean_dt_own > 0 else 0.0

        # flow
        signed = g["signed_qty_trader"].to_numpy(dtype=float)
        signed = np.where(np.isfinite(signed), signed, 0.0)
        abs_flow = float(np.sum(np.abs(signed)))
        net_flow = float(np.sum(signed))
        flow_imb = float(net_flow / abs_flow) if abs_flow > 0 else 0.0
        abs_flow_per_event = float(abs_flow / n) if n > 0 else 0.0
        net_flow_per_event = float(net_flow / n) if n > 0 else 0.0

        # price stats
        price = g["price"].to_numpy(dtype=float)
        mean_price = float(np.nanmean(price))
        std_price = float(np.nanstd(price))
        if np.isfinite(price).sum() >= 2:
            q25, q75 = np.nanpercentile(price, [25, 75])
        else:
            q25, q75 = (np.nan, np.nan)
        iqr_price = float(q75 - q25) if np.isfinite(q25) and np.isfinite(q75) else 0.0
        min_price = float(np.nanmin(price))
        max_price = float(np.nanmax(price))
        price_entropy = _entropy_from_prices(price, bins=12)

        # market deltas at execution times
        dprice = g.get("dprice", pd.Series([np.nan] * n)).to_numpy(dtype=float)
        logret = g.get("logret", pd.Series([np.nan] * n)).to_numpy(dtype=float)
        dt_tape = g.get("dt", pd.Series([np.nan] * n)).to_numpy(dtype=float)
        mean_abs_dprice = _safe_nanmean(np.abs(dprice))
        mean_abs_logret = _safe_nanmean(np.abs(logret))
        mean_dt_tape = _safe_nanmean(dt_tape)

        # context deviations
        cum_vwap = g.get("cum_vwap", pd.Series([np.nan] * n)).to_numpy(dtype=float)
        vwap_diff = price - cum_vwap
        mean_vwap_diff = float(np.nanmean(vwap_diff))
        mean_abs_vwap_diff = float(np.nanmean(np.abs(vwap_diff)))

        rm20 = g.get("roll_mean_price_20", pd.Series([np.nan] * n)).to_numpy(dtype=float)
        rs20 = g.get("roll_std_price_20", pd.Series([np.nan] * n)).to_numpy(dtype=float)
        rv20 = g.get("roll_vol_20", pd.Series([np.nan] * n)).to_numpy(dtype=float)
        ri20 = g.get("roll_imb_20", pd.Series([np.nan] * n)).to_numpy(dtype=float)

        mean_price_minus_rm20 = float(np.nanmean(price - rm20))
        std_price_minus_rm20 = float(np.nanstd(price - rm20))

        mean_rs20 = float(np.nanmean(rs20))
        mean_rv20 = float(np.nanmean(rv20))
        mean_abs_ri20 = float(np.nanmean(np.abs(ri20)))

        # activity rate
        t0, t1 = float(g["t"].iloc[0]), float(g["t"].iloc[-1])
        duration = max(t1 - t0, 1e-9)
        trade_rate = float(n / duration)

        rows.append({
            "file_id": file_id,
            "trader_id": trader_id,
            "label": label_mode,
            "n_events": float(n),
            "trade_rate": trade_rate,
            "aggr_ratio": aggr_ratio,
            "buy_ratio": buy_ratio,
            "mean_dt_own": mean_dt_own,
            "std_dt_own": std_dt_own,
            "burstiness": burstiness,
            "abs_flow": abs_flow,
            "net_flow": net_flow,
            "abs_flow_per_event": abs_flow_per_event,
            "net_flow_per_event": net_flow_per_event,
            "flow_imb": flow_imb,
            "mean_price": mean_price,
            "std_price": std_price,
            "iqr_price": iqr_price,
            "min_price": min_price,
            "max_price": max_price,
            "price_entropy": price_entropy,
            "mean_abs_dprice": mean_abs_dprice,
            "mean_abs_logret": mean_abs_logret,
            "mean_dt_tape": mean_dt_tape,
            "mean_vwap_diff": mean_vwap_diff,
            "mean_abs_vwap_diff": mean_abs_vwap_diff,
            "mean_price_minus_rm20": mean_price_minus_rm20,
            "std_price_minus_rm20": std_price_minus_rm20,
            "mean_rs20": mean_rs20,
            "mean_rv20": mean_rv20,
            "mean_abs_ri20": mean_abs_ri20,
        })

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    # median-impute
    feat_cols = [c for c in out.columns if c not in ("file_id", "trader_id", "label")]
    out = out.replace([np.inf, -np.inf], np.nan)
    med = out[feat_cols].median(numeric_only=True)
    out[feat_cols] = out[feat_cols].fillna(med)

    return out


def train_xgb_binary(trader_df: pd.DataFrame, seed: int = 42):
    # binary labels: AA=1, GVWY=0
    y = (trader_df["label"].astype(str) == "AA").astype(int)
    X = trader_df.drop(columns=["file_id", "trader_id", "label"]).copy()

    if len(trader_df) < 20:
        print("Too few per-trader samples:", len(trader_df))
        print("Label counts:\n", trader_df["label"].value_counts())
        raise SystemExit(1)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.10,
        random_state=seed,
        stratify=y
    )

    # Handle class imbalance (AA is minority): weight positives higher
    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    scale_pos_weight = (n_neg / max(n_pos, 1))

    model = XGBClassifier(
        objective="binary:logistic",
        n_estimators=600,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        min_child_weight=1,
        scale_pos_weight=scale_pos_weight,
        random_state=seed,
        eval_metric="logloss",
        n_jobs=-1,
        tree_method="hist",
    )

    model.fit(X_train, y_train)

    # Default threshold (0.5)
    proba = model.predict_proba(X_test)[:, 1]
    preds_05 = (proba >= 0.5).astype(int)
    acc_05 = accuracy_score(y_test, preds_05)

    print(f"Binary test accuracy @0.50 (AA=1 vs GVWY=0): {acc_05:.4f}\n")
    print("Classification report @0.50:")
    print(classification_report(y_test, preds_05, target_names=["GVWY", "AA"], digits=4, zero_division=0))

    print("Confusion matrix @0.50 (rows=true, cols=pred):")
    cm_05 = confusion_matrix(y_test, preds_05, labels=[0, 1])
    print(pd.DataFrame(cm_05, index=["true_GVWY","true_AA"], columns=["pred_GVWY","pred_AA"]))

    # Threshold tuning to improve AA F1 (useful under imbalance)
    best_thr = 0.5
    best_f1 = -1.0
    for thr in np.arange(0.10, 0.91, 0.05):
        preds_thr = (proba >= thr).astype(int)
        f1_aa = f1_score(y_test, preds_thr, pos_label=1, zero_division=0)
        if f1_aa > best_f1:
            best_f1 = f1_aa
            best_thr = float(thr)

    preds_best = (proba >= best_thr).astype(int)
    acc_best = accuracy_score(y_test, preds_best)
    print(f"\nBest threshold by AA F1: thr={best_thr:.2f}  AA_F1={best_f1:.4f}  acc={acc_best:.4f}\n")
    print("Classification report @best thr:")
    print(classification_report(y_test, preds_best, target_names=["GVWY", "AA"], digits=4, zero_division=0))

    importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    print("\nTop 25 feature importances:")
    print(importances.head(25))

    return model


if __name__ == "__main__":
    dfs = [load_trade_tape(p) for p in CSV_PATHS]
    df = pd.concat(dfs, ignore_index=True)

    events = to_trader_events(df)
    print("Trade rows (all files):", len(df))
    print("Event rows (aggressor+passive):", len(events))
    print("Event label counts:\n", events["label"].value_counts(), "\n")

    trader_df = build_per_trader_features(events, min_events=1)
    print("Per-trader samples:", len(trader_df))
    print("Per-trader label counts:\n", trader_df["label"].value_counts(), "\n")

    _ = train_xgb_binary(trader_df, seed=42)