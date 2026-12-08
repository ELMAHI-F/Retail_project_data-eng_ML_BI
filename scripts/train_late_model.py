"""
Late-delivery prediction (V3): point-in-time history features + gradient boosting.

  FEATURE_SET=full  (default)  all features, writes marts.pred_late_risk
  FEATURE_SET=base             order-level features only (ablation: measures the gain of the history features)
"""
import math
import os
import tempfile
import warnings

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sqlalchemy import create_engine

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------ config
SEED = 42
FEATURE_SET = os.getenv("FEATURE_SET", "full").lower()
HOST = os.getenv("WAREHOUSE_HOST", os.getenv("DB_HOST", "localhost"))
PORT = os.getenv("WAREHOUSE_PORT", os.getenv("DB_PORT", "5433"))
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
SOURCE = "marts.ml_late_features"
TARGET = "label_is_late"

NUM_BASE = ["purchase_dow", "purchase_month", "purchase_week", "purchase_hour", "estimated_days",
            "price", "freight", "n_items", "weight_g", "volume_cm3", "n_sellers", "n_categories",
            "freight_to_price_ratio", "avg_item_weight_g", "same_state"]
NUM_HISTORY = ["seller_n_orders", "seller_late_rate", "seller_late_rate_recent", "seller_avg_days",
               "seller_orders_14d", "category_late_rate", "category_late_rate_recent", "category_avg_days",
               "route_n_orders", "route_late_rate", "route_late_rate_recent", "route_avg_days",
               "route_orders_14d", "dest_late_rate", "dest_late_rate_recent", "dest_avg_days",
               "dest_orders_7d", "platform_late_rate_30d", "platform_avg_days_30d", "platform_orders_7d",
               "slack_vs_route", "slack_vs_seller", "slack_vs_dest"]
CAT = ["customer_state", "seller_state", "main_category"]
NUM = NUM_BASE if FEATURE_SET == "base" else NUM_BASE + NUM_HISTORY
FEATS = NUM + CAT

TRAIN_RATIO, VALID_RATIO = 0.70, 0.15
GRID = [{"learning_rate": lr, "max_leaf_nodes": leaves}
        for lr in (0.04, 0.08) for leaves in (15, 31, 63)]
MAX_ITER, STEP, PATIENCE = 600, 25, 4


# ------------------------------------------------------------------ data
def load_data(engine):
    cols = ["order_id", "order_date", TARGET] + FEATS
    df = pd.read_sql(f"select {', '.join(cols)} from {SOURCE} where {TARGET} is not null", engine)
    df["order_date"] = pd.to_datetime(df["order_date"])
    df[TARGET] = df[TARGET].astype(int)
    assert df[TARGET].isin([0, 1]).all() and df["order_id"].is_unique
    return df.sort_values(["order_date", "order_id"]).reset_index(drop=True)


def split_by_date(df):
    dates = np.array(sorted(df["order_date"].unique()))
    a = int(len(dates) * TRAIN_RATIO)
    b = int(len(dates) * (TRAIN_RATIO + VALID_RATIO))
    parts = {"train": df[df.order_date.isin(dates[:a])].copy(),
             "validation": df[df.order_date.isin(dates[a:b])].copy(),
             "test": df[df.order_date.isin(dates[b:])].copy()}
    for name, p in parts.items():
        print(f"{name:11} {len(p):6,} rows | {p.order_date.min().date()} -> {p.order_date.max().date()}"
              f" | late rate {p[TARGET].mean():.2%}")
    assert parts["train"].order_date.max() < parts["validation"].order_date.min()
    assert parts["validation"].order_date.max() < parts["test"].order_date.min()
    return parts


def prepare(df, parts):
    for col in NUM:
        for p in (*parts.values(), df):
            p[col] = pd.to_numeric(p[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    for col in CAT:                                   # vocabulary learned on train only
        levels = sorted(parts["train"][col].fillna("__MISSING__").astype(str).unique())
        for p in (*parts.values(), df):
            p[col] = pd.Categorical(p[col].fillna("__MISSING__").astype(str), categories=levels)


# ------------------------------------------------------------------ metrics
def best_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(prec), where=(prec + rec) > 0)
    return float(thr[int(np.argmax(f1))])


def metrics(y, p, thr):
    y = np.asarray(y)
    pred = (p >= thr).astype(int)
    k = max(1, math.ceil(len(p) * 0.10))
    top = float(y[np.argsort(p)[-k:]].mean())
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0), "f1": f1_score(y, pred, zero_division=0),
            "precision_top10pct": top, "lift_top10pct": top / float(y.mean()), "threshold": thr}


def show(name, m):
    print(f"\n{name}\n" + "-" * 42)
    for k, v in m.items():
        print(f"{k:22}: {v:.4f}")


# ------------------------------------------------------------------ models
def fit_baseline(tr, va, te):
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), CAT)])
    model = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000, class_weight="balanced",
                                                               random_state=SEED))])
    prep = lambda d: d[FEATS].assign(**{c: d[c].astype(object) for c in CAT})
    model.fit(prep(tr), tr[TARGET])
    thr = best_threshold(va[TARGET], model.predict_proba(prep(va))[:, 1])
    return metrics(te[TARGET], model.predict_proba(prep(te))[:, 1], thr)


def fit_hgb(tr, va):
    """Small grid; for each config the number of trees is chosen on validation PR-AUC (warm start)."""
    best = None
    for cfg in GRID:
        m = HistGradientBoostingClassifier(max_iter=STEP, min_samples_leaf=50, l2_regularization=1.0,
                                           categorical_features="from_dtype", early_stopping=False,
                                           warm_start=True, random_state=SEED, **cfg)
        top, top_it, bad = -1.0, STEP, 0
        for it in range(STEP, MAX_ITER + 1, STEP):
            m.set_params(max_iter=it)
            m.fit(tr[FEATS], tr[TARGET])
            ap = average_precision_score(va[TARGET], m.predict_proba(va[FEATS])[:, 1])
            if ap > top + 1e-5:
                top, top_it, bad = ap, it, 0
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
        print(f"  {cfg} -> best iter {top_it}, validation PR-AUC {top:.4f}")
        if best is None or top > best[0]:
            best = (top, top_it, cfg)
    ap, n_iter, cfg = best
    final = HistGradientBoostingClassifier(max_iter=n_iter, min_samples_leaf=50, l2_regularization=1.0,
                                           categorical_features="from_dtype", early_stopping=False,
                                           random_state=SEED, **cfg)
    final.fit(tr[FEATS], tr[TARGET])
    return final, n_iter, cfg, ap


# ------------------------------------------------------------------ main
def main():
    engine = create_engine(f"postgresql+psycopg2://retail:retail@{HOST}:{PORT}/retail", pool_pre_ping=True)
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("late_delivery_v3")

    print(f"feature set: {FEATURE_SET} ({len(FEATS)} features)")
    df = load_data(engine)
    parts = split_by_date(df)
    prepare(df, parts)
    tr, va, te = parts["train"], parts["validation"], parts["test"]

    with mlflow.start_run(run_name=f"hgb_{FEATURE_SET}"):
        mlflow.log_params({"feature_set": FEATURE_SET, "n_features": len(FEATS), "grid_size": len(GRID),
                           "split": "chronological_by_date", "threshold": "validation_max_f1"})
        mlflow.log_metric("test_base_rate", float(te[TARGET].mean()))

        base = fit_baseline(tr, va, te)
        show("LOGISTIC BASELINE (test)", base)
        for k, v in base.items():
            mlflow.log_metric(f"baseline_{k}", v)

        print("\nHGB search:")
        model, n_iter, cfg, val_ap = fit_hgb(tr, va)
        thr = best_threshold(va[TARGET], model.predict_proba(va[FEATS])[:, 1])
        res = metrics(te[TARGET], model.predict_proba(te[FEATS])[:, 1], thr)
        show(f"HGB {FEATURE_SET.upper()} (test)", res)
        mlflow.log_params({"best_iteration": n_iter, **cfg})
        mlflow.log_metric("best_validation_pr_auc", val_ap)
        for k, v in res.items():
            mlflow.log_metric(f"hgb_{k}", v)

        sub = va.sample(min(20000, len(va)), random_state=SEED)
        pi = permutation_importance(model, sub[FEATS], sub[TARGET], scoring="average_precision",
                                    n_repeats=3, random_state=SEED, n_jobs=1)
        imp = pd.DataFrame({"feature": FEATS, "importance": pi.importances_mean}) \
                .sort_values("importance", ascending=False)
        print("\nTop 15 features (permutation, validation PR-AUC drop):")
        print(imp.head(15).to_string(index=False))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, f"feature_importance_{FEATURE_SET}.csv")
            imp.to_csv(path, index=False)
            mlflow.log_artifact(path)
        try:
            mlflow.sklearn.log_model(model, "model")
        except Exception as e:                        # artifact problems must not lose the metrics
            print("WARNING: model artifact not logged:", e)

        if FEATURE_SET == "full":
            out = pd.DataFrame({
                "order_id": df["order_id"], "order_date": df["order_date"],
                "split": np.select([df.order_id.isin(tr.order_id), df.order_id.isin(va.order_id)],
                                   ["train", "validation"], default="test"),
                "y_true": df[TARGET].astype(int),
                "late_probability": model.predict_proba(df[FEATS])[:, 1]})
            out["predicted_is_late"] = (out["late_probability"] >= thr).astype(int)
            out["classification_threshold"] = thr
            out["model_name"] = "HistGradientBoosting_V3"
            out.to_sql("pred_late_risk", engine, schema="marts", if_exists="replace",
                       index=False, chunksize=2000, method="multi")
            print(f"\nwrote marts.pred_late_risk: {len(out):,} rows")
        else:
            print("\nablation run: predictions table left untouched")
    engine.dispose()


if __name__ == "__main__":
    main()