import numpy as np
import pandas as pd
import os

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from xgboost import XGBClassifier

CSV_PATHS = [
    "/Users/simonwu/Downloads/Threaded-Bristol-Stock-Exchange/batch_outputs/trades_B_mixed_sched_6-0-6-6-0-0__run01__seed1225934013.csv",
    "/Users/simonwu/Downloads/Threaded-Bristol-Stock-Exchange/batch_outputs/trades_B_mixed_sched_6-0-6-6-0-0__run02__seed380823547.csv",
    "/Users/simonwu/Downloads/Threaded-Bristol-Stock-Exchange/batch_outputs/trades_B_mixed_sched_6-0-6-6-0-0__run03__seed2023332520.csv",
    "/Users/simonwu/Downloads/Threaded-Bristol-Stock-Exchange/batch_outputs/trades_B_mixed_sched_6-0-6-6-0-0__run04__seed321914042.csv",
    "/Users/simonwu/Downloads/Threaded-Bristol-Stock-Exchange/batch_outputs/trades_B_mixed_sched_6-0-6-6-0-0__run05__seed104905168.csv",
]


ALLOWED_LABELS = {"ZIC", "GDX", "AA"}  # 3-class for this file

# Feature columns produced by build_per_trader_features (used to keep schema even if no traders pass filters)
TRADER_FEATURE_COLUMNS = [
    "file_id", "trader_id", "label",
    "n_events", "trade_rate",
    "aggr_ratio", "buy_ratio",
    "mean_dt_own", "std_dt_own", "burstiness",
    "abs_flow", "net_flow", "flow_imb",
    "mean_price", "std_price", "iqr_price", "min_price", "max_price", "price_entropy",
    "mean_abs_dprice", "mean_abs_logret", "mean_dt_tape",
    "mean_vwap_diff", "mean_abs_vwap_diff",
    "mean_price_minus_rm20", "std_price_minus_rm20",
    "mean_rs20", "mean_rv20", "mean_abs_ri20",
]


def _to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _entropy_from_prices(prices: np.ndarray, bins: int = 10) -> float:
    prices = prices[np.isfinite(prices)]
    if prices.size < 3:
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

    # Normalize label columns
    df["aggressor_type"] = df["aggressor_type"].astype(str).str.upper().str.strip()
    df["passive_type"] = df["passive_type"].astype(str).str.upper().str.strip()

    # Numeric conversions (blank cells -> NaN)
    num_cols = [
        "t", "price", "qty", "signed_qty", "dt", "dprice", "logret",
        "roll_mean_price_5", "roll_std_price_5",
        "roll_mean_price_20", "roll_std_price_20",
        "roll_vol_5", "roll_vol_20",
        "roll_imb_5", "roll_imb_20",
        "cum_vol", "cum_vwap",
    ]
    for c in num_cols:
        if c in df.columns:
            df[c] = _to_num(df[c])

    # Categorical
    df["aggressor_side"] = df.get("aggressor_side", "").astype(str).str.upper().str.strip().replace({"NAN": ""})

    return df


def to_trader_events(df: pd.DataFrame) -> pd.DataFrame:
    """Create one event per trader per trade (aggressor + passive).
    trader_id is only used for grouping; it is NOT used as a model feature."""

    # Aggressor events
    a = df.copy()
    a["trader_id"] = a["aggressor"].astype(str)
    a["label"] = a["aggressor_type"].astype(str)
    a["role"] = "A"
    a["side"] = a["aggressor_side"].astype(str)
    a["signed_qty_trader"] = a["signed_qty"]

    # Passive events
    p = df.copy()
    p["trader_id"] = p["passive"].astype(str)
    p["label"] = p["passive_type"].astype(str)
    p["role"] = "P"
    # Opposite side of the aggressor
    p["side"] = np.where(df["aggressor_side"] == "B", "S", np.where(df["aggressor_side"] == "S", "B", ""))
    p["signed_qty_trader"] = -p["signed_qty"]

    events = pd.concat([a, p], ignore_index=True)

    # Keep only the labels we care about in this run
    events = events[events["label"].isin(ALLOWED_LABELS)].copy()

    # Keep only columns needed for aggregation
    keep = [
        "file_id", "trader_id", "label", "role", "side",
        "t", "price", "qty", "signed_qty_trader",
        "dt", "dprice", "logret",
        "roll_mean_price_5", "roll_std_price_5",
        "roll_mean_price_20", "roll_std_price_20",
        "roll_vol_5", "roll_vol_20",
        "roll_imb_5", "roll_imb_20",
        "cum_vol", "cum_vwap",
    ]
    keep = [c for c in keep if c in events.columns]
    return events[keep].copy()


def build_per_trader_features(events: pd.DataFrame, min_events: int = 1) -> pd.DataFrame:
    """Aggregate trader event logs into one feature vector per trader."""

    rows = []
    for (file_id, trader_id), g in events.groupby(["file_id", "trader_id"], sort=False):
        # Determine label for the trader (should be consistent)
        labels = g["label"].dropna().astype(str)
        if labels.empty:
            continue
        label_mode = labels.mode().iloc[0]
        # Keep the trader even if there is occasional label noise; use the modal label.

        g = g.sort_values("t")
        n = len(g)
        if n < min_events:
            continue

        # Role / aggressiveness
        is_aggr = (g["role"] == "A").astype(int)
        aggr_ratio = float(is_aggr.mean())

        # Side / directional tendency
        is_buy = (g["side"] == "B").astype(int)
        buy_ratio = float(is_buy.mean())

        # Timing between trader's own events
        own_dt = g["t"].diff().to_numpy(dtype=float)
        mean_dt_own = float(np.nanmean(own_dt)) if n >= 2 else 0.0
        std_dt_own = float(np.nanstd(own_dt)) if n >= 2 else 0.0
        burstiness = float(std_dt_own / mean_dt_own) if mean_dt_own > 0 else 0.0

        # Flow stats
        signed = g["signed_qty_trader"].to_numpy(dtype=float)
        signed = np.where(np.isfinite(signed), signed, 0.0)
        abs_flow = float(np.sum(np.abs(signed)))
        net_flow = float(np.sum(signed))
        flow_imb = float(net_flow / abs_flow) if abs_flow > 0 else 0.0

        # Price stats
        price = g["price"].to_numpy(dtype=float)
        mean_price = float(np.nanmean(price))
        std_price = float(np.nanstd(price))
        if np.isfinite(price).sum() >= 2:
            q25, q75 = np.nanpercentile(price, [25, 75])
        else:
            q25, q75 = (np.nan, np.nan)
        iqr_price = float(q75 - q25)
        min_price = float(np.nanmin(price))
        max_price = float(np.nanmax(price))
        price_entropy = _entropy_from_prices(price, bins=10)

        # Price changes at the times they trade (market-level deltas)
        dprice = g.get("dprice", pd.Series([np.nan] * n)).to_numpy(dtype=float)
        logret = g.get("logret", pd.Series([np.nan] * n)).to_numpy(dtype=float)
        dt_tape = g.get("dt", pd.Series([np.nan] * n)).to_numpy(dtype=float)
        mean_abs_dprice = float(np.nanmean(np.abs(dprice)))
        mean_abs_logret = float(np.nanmean(np.abs(logret)))
        mean_dt_tape = float(np.nanmean(dt_tape))

        # Execution vs market context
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

        # Market-condition preferences (when this trader trades)
        mean_rs20 = float(np.nanmean(rs20))
        mean_rv20 = float(np.nanmean(rv20))
        mean_abs_ri20 = float(np.nanmean(np.abs(ri20)))

        # Activity rate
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
        # Return an empty dataframe with the expected schema so downstream code doesn't crash.
        return pd.DataFrame(columns=TRADER_FEATURE_COLUMNS)

    # Impute NaNs (median) for model stability
    feature_cols = [c for c in out.columns if c not in ("file_id", "trader_id", "label")]
    out = out.replace([np.inf, -np.inf], np.nan)
    med = out[feature_cols].median(numeric_only=True)
    out[feature_cols] = out[feature_cols].fillna(med)

    return out


def train_xgb_3class(trader_df: pd.DataFrame, seed: int = 42):
    # 90/10 split by trader (this matches your goal: predict trader type from their logs)
    X = trader_df.drop(columns=["file_id", "trader_id", "label"]).copy()
    y = trader_df["label"].copy()

    if len(trader_df) < 10:
        print(f"Not enough per-trader samples for a 90/10 split (n={len(trader_df)}). Add more runs / longer sessions, or lower filters.")
        print("Per-trader label counts:\n", y.value_counts())
        raise SystemExit(1)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.10,
        random_state=seed,
        stratify=y
    )

    classes = sorted(y.unique())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    idx_to_class = {i: c for c, i in class_to_idx.items()}

    y_train_i = y_train.map(class_to_idx).astype(int)
    y_test_i = y_test.map(class_to_idx).astype(int)

    model = XGBClassifier(
        objective="multi:softprob",
        num_class=len(classes),
        n_estimators=800,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        min_child_weight=1,
        random_state=seed,
        eval_metric="mlogloss",
        n_jobs=-1,
        tree_method="hist",
    )

    model.fit(X_train, y_train_i)

    preds_i = model.predict(X_test)
    preds = pd.Series(preds_i).map(idx_to_class)

    acc = accuracy_score(y_test, preds)
    print(f"Per-trader test accuracy: {acc:.4f}\n")

    print("Classification report:")
    print(classification_report(y_test, preds, digits=4))

    print("Confusion matrix (rows=true, cols=pred):")
    print(pd.DataFrame(
        confusion_matrix(y_test, preds, labels=classes),
        index=[f"true_{c}" for c in classes],
        columns=[f"pred_{c}" for c in classes]
    ))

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
    if trader_df.empty:
        print("No traders passed the min_events filter. Try lowering min_events further (e.g., 2) or check event counts per trader.")
        print("Events per (file_id, trader_id) top 10:\n", events.groupby(["file_id", "trader_id"]).size().sort_values(ascending=False).head(10))
        raise SystemExit(1)
    print("Per-trader samples:", len(trader_df))
    print("Per-trader label counts:\n", trader_df["label"].value_counts(), "\n")

    model = train_xgb_3class(trader_df, seed=42)