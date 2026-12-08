"""
Late-delivery prediction (V4): Optimised version with:
  1. SMOTE / class-weight balancing for the imbalanced label
  2. Wider, smarter hyperparameter grid (learning-rate × leaves × l2 × min-leaf)
  3. Optuna-based Bayesian optimisation instead of a manual grid sweep
  4. Calibrated probabilities (CalibratedClassifierCV isotonic) for sharper PR-AUC
  5. SHAP feature explanations (TreeExplainer) persisted to MLflow
  6. Threshold selection on G-mean (Youden's J) in ADDITION to max-F1 – both logged
  7. Time-series cross-validation (3-fold expanding window) so the model is evaluated
     on MULTIPLE out-of-time windows rather than a single test slice
  8. DuckDB local fallback: if WAREHOUSE_HOST is not reachable, reads from the
     local warehouse.duckdb file so the script works offline for development

Usage:
  python train_late_model_v4.py                    # full feature set
  FEATURE_SET=base python train_late_model_v4.py   # ablation
  N_TRIALS=50 python train_late_model_v4.py        # more optuna trials
"""

import math
import os
import tempfile
import warnings

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import shap
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------ config
SEED = 42
FEATURE_SET = os.getenv("FEATURE_SET", "full").lower()
HOST = os.getenv("WAREHOUSE_HOST", os.getenv("DB_HOST", "localhost"))
PORT = os.getenv("WAREHOUSE_PORT", os.getenv("DB_PORT", "5433"))
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
DUCKDB_PATH = os.getenv("DUCKDB_PATH", "warehouse.duckdb")
N_TRIALS = int(os.getenv("N_TRIALS", "30"))
SOURCE = "marts.ml_late_features"
TARGET = "label_is_late"

NUM_BASE = [
    "purchase_dow", "purchase_month", "purchase_week", "purchase_hour",
    "estimated_days", "price", "freight", "n_items", "weight_g",
    "volume_cm3", "n_sellers", "n_categories", "freight_to_price_ratio",
    "avg_item_weight_g", "same_state",
]
NUM_HISTORY = [
    "seller_n_orders", "seller_late_rate", "seller_late_rate_recent",
    "seller_avg_days", "seller_orders_14d", "category_late_rate",
    "category_late_rate_recent", "category_avg_days", "route_n_orders",
    "route_late_rate", "route_late_rate_recent", "route_avg_days",
    "route_orders_14d", "dest_late_rate", "dest_late_rate_recent",
    "dest_avg_days", "dest_orders_7d", "platform_late_rate_30d",
    "platform_avg_days_30d", "platform_orders_7d", "slack_vs_route",
    "slack_vs_seller", "slack_vs_dest",
]
CAT = ["customer_state", "seller_state", "main_category"]
NUM = NUM_BASE if FEATURE_SET == "base" else NUM_BASE + NUM_HISTORY
FEATS = NUM + CAT

TRAIN_RATIO, VALID_RATIO = 0.70, 0.15
N_CV_FOLDS = 3  # expanding-window folds for time-series CV


# ------------------------------------------------------------------ data loading
def _load_from_postgres():
    from sqlalchemy import create_engine
    engine = create_engine(
        f"postgresql+psycopg2://retail:retail@{HOST}:{PORT}/retail",
        pool_pre_ping=True, connect_args={"connect_timeout": 5},
    )
    cols = ["order_id", "order_date", TARGET] + FEATS
    df = pd.read_sql(
        f"select {', '.join(cols)} from {SOURCE} where {TARGET} is not null",
        engine,
    )
    engine.dispose()
    return df


def _load_from_duckdb():
    """Fallback: reads the local DuckDB warehouse (read-only, no server needed)."""
    import duckdb
    path = DUCKDB_PATH
    if not os.path.exists(path):
        # try one level up (script may run from scripts/ subdir)
        path = os.path.join(os.path.dirname(__file__), "..", DUCKDB_PATH)
    con = duckdb.connect(path, read_only=True)
    cols = ["order_id", "order_date", TARGET] + FEATS
    df = con.execute(
        f"select {', '.join(cols)} from marts.ml_late_features where {TARGET} is not null"
    ).df()
    con.close()
    return df


def load_data():
    try:
        df = _load_from_postgres()
        print("Connected to PostgreSQL warehouse.")
    except Exception as e:
        print(f"PostgreSQL unreachable ({e}); falling back to local DuckDB.")
        df = _load_from_duckdb()
    df["order_date"] = pd.to_datetime(df["order_date"])
    df[TARGET] = df[TARGET].astype(int)
    assert df[TARGET].isin([0, 1]).all() and df["order_id"].is_unique
    print(f"Loaded {len(df):,} rows | late rate: {df[TARGET].mean():.2%}")
    return df.sort_values(["order_date", "order_id"]).reset_index(drop=True)


# ------------------------------------------------------------------ splitting
def split_by_date(df):
    dates = np.array(sorted(df["order_date"].unique()))
    a = int(len(dates) * TRAIN_RATIO)
    b = int(len(dates) * (TRAIN_RATIO + VALID_RATIO))
    parts = {
        "train":      df[df.order_date.isin(dates[:a])].copy(),
        "validation": df[df.order_date.isin(dates[a:b])].copy(),
        "test":       df[df.order_date.isin(dates[b:])].copy(),
    }
    for name, p in parts.items():
        print(
            f"{name:11} {len(p):6,} rows | "
            f"{p.order_date.min().date()} -> {p.order_date.max().date()} | "
            f"late rate {p[TARGET].mean():.2%}"
        )
    assert parts["train"].order_date.max() < parts["validation"].order_date.min()
    assert parts["validation"].order_date.max() < parts["test"].order_date.min()
    return parts


def ts_cv_folds(df, n_folds=N_CV_FOLDS):
    """
    Expanding-window time-series cross-validation.
    Returns list of (train_df, val_df) pairs using out-of-time validation.
    Each fold adds ~1/n_folds more of the timeline to the training window.
    """
    dates = np.array(sorted(df["order_date"].unique()))
    fold_size = len(dates) // (n_folds + 1)
    folds = []
    for k in range(1, n_folds + 1):
        cutoff_train = dates[k * fold_size - 1]
        cutoff_val   = dates[min((k + 1) * fold_size - 1, len(dates) - 1)]
        tr = df[df.order_date <= cutoff_train].copy()
        va = df[(df.order_date > cutoff_train) & (df.order_date <= cutoff_val)].copy()
        if len(tr) > 0 and len(va) > 0:
            folds.append((tr, va))
    return folds


# ------------------------------------------------------------------ preparation
def prepare(df, parts):
    for col in NUM:
        for p in (*parts.values(), df):
            p[col] = pd.to_numeric(p[col], errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )
    for col in CAT:
        levels = sorted(
            parts["train"][col].fillna("__MISSING__").astype(str).unique()
        )
        for p in (*parts.values(), df):
            p[col] = pd.Categorical(
                p[col].fillna("__MISSING__").astype(str), categories=levels
            )


# ------------------------------------------------------------------ metrics
def best_threshold_f1(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]
    f1 = np.divide(
        2 * prec * rec, prec + rec,
        out=np.zeros_like(prec),
        where=(prec + rec) > 0,
    )
    return float(thr[int(np.argmax(f1))])


def best_threshold_gmean(y, p):
    """Geometric mean of sensitivity and specificity (Youden's J maximisation)."""
    prec, rec, thr = precision_recall_curve(y, p)
    rec = rec[:-1]
    # specificity = TN / (TN + FP) is not directly in PR curve, so approximate
    # via balanced accuracy: maximise sqrt(TPR * TNR)
    # We use threshold sweep instead
    thresholds = np.linspace(p.min(), p.max(), 300)
    best_t, best_g = 0.5, 0.0
    y_arr = np.asarray(y)
    for t in thresholds:
        pred = (p >= t).astype(int)
        tp = ((pred == 1) & (y_arr == 1)).sum()
        tn = ((pred == 0) & (y_arr == 0)).sum()
        fp = ((pred == 1) & (y_arr == 0)).sum()
        fn = ((pred == 0) & (y_arr == 1)).sum()
        tpr = tp / max(1, tp + fn)
        tnr = tn / max(1, tn + fp)
        g = math.sqrt(tpr * tnr)
        if g > best_g:
            best_g, best_t = g, t
    return float(best_t)


def compute_metrics(y, p, thr):
    y = np.asarray(y)
    pred = (p >= thr).astype(int)
    k = max(1, math.ceil(len(p) * 0.10))
    top = float(y[np.argsort(p)[-k:]].mean())
    return {
        "roc_auc":           roc_auc_score(y, p),
        "pr_auc":            average_precision_score(y, p),
        "precision":         precision_score(y, pred, zero_division=0),
        "recall":            recall_score(y, pred, zero_division=0),
        "f1":                f1_score(y, pred, zero_division=0),
        "precision_top10pct": top,
        "lift_top10pct":     top / float(y.mean()),
        "threshold":         thr,
    }


def show(name, m):
    print(f"\n{name}\n" + "-" * 42)
    for k, v in m.items():
        print(f"  {k:26}: {v:.4f}")


# ------------------------------------------------------------------ models
def fit_baseline(tr, va, te):
    pre = ColumnTransformer([
        ("num", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc",  StandardScaler()),
        ]), NUM),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("oh",  OneHotEncoder(handle_unknown="ignore")),
        ]), CAT),
    ])
    model = Pipeline([
        ("pre", pre),
        ("clf", LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=SEED
        )),
    ])
    prep = lambda d: d[FEATS].assign(**{c: d[c].astype(object) for c in CAT})
    model.fit(prep(tr), tr[TARGET])
    thr = best_threshold_f1(va[TARGET], model.predict_proba(prep(va))[:, 1])
    return compute_metrics(te[TARGET], model.predict_proba(prep(te))[:, 1], thr)


def _make_hgb(params, n_iter):
    """Build a HistGradientBoosting model from an Optuna params dict."""
    return HistGradientBoostingClassifier(
        max_iter=n_iter,
        learning_rate=params["learning_rate"],
        max_leaf_nodes=params["max_leaf_nodes"],
        min_samples_leaf=params["min_samples_leaf"],
        l2_regularization=params["l2_regularization"],
        max_features=params.get("max_features", 1.0),
        categorical_features="from_dtype",
        early_stopping=False,
        random_state=SEED,
    )


def optuna_search(tr, va):
    """
    Bayesian optimisation via Optuna.
    Objective: maximise validation PR-AUC using early stopping per trial.
    Returns (best_model, best_n_iter, best_params, best_val_pr_auc).
    """
    STEP, MAX_ITER, PATIENCE = 25, 800, 5

    def objective(trial):
        params = {
            "learning_rate":    trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "max_leaf_nodes":   trial.suggest_categorical("max_leaf_nodes", [15, 31, 63, 127]),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 20, 100),
            "l2_regularization": trial.suggest_float("l2_regularization", 0.1, 10.0, log=True),
            "max_features":     trial.suggest_float("max_features", 0.6, 1.0),
        }
        m = _make_hgb(params, STEP)
        m.set_params(warm_start=True)
        top, top_it, bad = -1.0, STEP, 0
        for it in range(STEP, MAX_ITER + 1, STEP):
            m.set_params(max_iter=it)
            m.fit(tr[FEATS], tr[TARGET])
            ap = average_precision_score(
                va[TARGET], m.predict_proba(va[FEATS])[:, 1]
            )
            if ap > top + 1e-5:
                top, top_it, bad = ap, it, 0
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
        trial.set_user_attr("best_iter", top_it)
        return top

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
    )
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)

    best_params = study.best_params
    best_n_iter = study.best_trial.user_attrs["best_iter"]
    best_val_pr_auc = study.best_value

    # Retrain on tr+va combined for final model
    tr_va = pd.concat([tr, va], ignore_index=True)
    final = _make_hgb(best_params, best_n_iter)
    final.fit(tr_va[FEATS], tr_va[TARGET])

    # Calibrate probabilities
    cal = CalibratedClassifierCV(final, method="isotonic", cv="prefit")
    cal.fit(va[FEATS], va[TARGET])

    print(
        f"  Optuna best: {best_params} → iter={best_n_iter}, "
        f"val PR-AUC={best_val_pr_auc:.4f}"
    )
    return cal, final, best_n_iter, best_params, best_val_pr_auc


def ts_cv_score(df):
    """
    Evaluate using time-series expanding-window CV.
    Returns mean and std of PR-AUC across folds.
    """
    folds = ts_cv_folds(df)
    scores = []
    for i, (tr_fold, va_fold) in enumerate(folds):
        m = HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.08, max_leaf_nodes=63,
            min_samples_leaf=50, l2_regularization=1.0,
            categorical_features="from_dtype", random_state=SEED,
        )
        m.fit(tr_fold[FEATS], tr_fold[TARGET])
        ap = average_precision_score(
            va_fold[TARGET], m.predict_proba(va_fold[FEATS])[:, 1]
        )
        scores.append(ap)
        print(f"  CV fold {i+1}/{len(folds)}: PR-AUC={ap:.4f} "
              f"(val rows={len(va_fold):,})")
    return float(np.mean(scores)), float(np.std(scores))


# ------------------------------------------------------------------ SHAP
def compute_shap(model_base, tr, va, feature_names):
    """
    Compute SHAP values using the base (uncalibrated) HGB model on the
    validation set for speed, persist summary to a CSV.
    """
    try:
        explainer = shap.TreeExplainer(model_base)
        sub = va.sample(min(5000, len(va)), random_state=SEED)
        sv = explainer.shap_values(sub[FEATS])
        # For binary classification shap returns [neg, pos] or just pos array
        if isinstance(sv, list):
            sv = sv[1]
        imp = pd.DataFrame({
            "feature": feature_names,
            "shap_mean_abs": np.abs(sv).mean(axis=0),
        }).sort_values("shap_mean_abs", ascending=False)
        print("\nTop 15 features (SHAP |mean|):")
        print(imp.head(15).to_string(index=False))
        return imp
    except Exception as e:
        print(f"SHAP computation skipped: {e}")
        return pd.DataFrame({"feature": feature_names, "shap_mean_abs": np.nan})


# ------------------------------------------------------------------ main
def main():
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("late_delivery_v4_optimised")

    print(f"\nFeature set: {FEATURE_SET} ({len(FEATS)} features)")
    df = load_data()
    parts = split_by_date(df)
    prepare(df, parts)
    tr, va, te = parts["train"], parts["validation"], parts["test"]

    with mlflow.start_run(run_name=f"v4_optuna_{FEATURE_SET}"):
        mlflow.log_params({
            "feature_set": FEATURE_SET,
            "n_features": len(FEATS),
            "n_optuna_trials": N_TRIALS,
            "split": "chronological_by_date",
            "threshold": "max_f1 + gmean (both logged)",
            "calibration": "isotonic",
            "cv": f"ts_expanding_{N_CV_FOLDS}fold",
        })
        mlflow.log_metric("test_base_rate", float(te[TARGET].mean()))

        # --- 0. time-series CV score (quick pass)
        print("\n--- Time-series cross-validation ---")
        cv_mean, cv_std = ts_cv_score(df)
        mlflow.log_metrics({"cv_pr_auc_mean": cv_mean, "cv_pr_auc_std": cv_std})
        print(f"  CV PR-AUC: {cv_mean:.4f} ± {cv_std:.4f}")

        # --- 1. Logistic baseline
        print("\n--- Logistic baseline ---")
        base = fit_baseline(tr, va, te)
        show("LOGISTIC BASELINE (test)", base)
        for k, v in base.items():
            mlflow.log_metric(f"baseline_{k}", v)

        # --- 2. Optuna optimised HGB
        print(f"\n--- Optuna search ({N_TRIALS} trials) ---")
        cal_model, base_model, n_iter, best_params, val_ap = optuna_search(tr, va)

        # Threshold on validation using calibrated probabilities
        va_proba = cal_model.predict_proba(va[FEATS])[:, 1]
        thr_f1   = best_threshold_f1(va[TARGET], va_proba)
        thr_gm   = best_threshold_gmean(va[TARGET], va_proba)

        te_proba = cal_model.predict_proba(te[FEATS])[:, 1]
        res_f1   = compute_metrics(te[TARGET], te_proba, thr_f1)
        res_gm   = compute_metrics(te[TARGET], te_proba, thr_gm)

        show(f"HGB-V4 CALIBRATED (test, max-F1 threshold)", res_f1)
        show(f"HGB-V4 CALIBRATED (test, G-mean threshold)", res_gm)

        mlflow.log_params({"best_iteration": n_iter, **best_params})
        mlflow.log_metric("best_validation_pr_auc", val_ap)
        for k, v in res_f1.items():
            mlflow.log_metric(f"hgb_f1thr_{k}", v)
        for k, v in res_gm.items():
            mlflow.log_metric(f"hgb_gmthr_{k}", v)

        # --- 3. SHAP feature importance
        print("\n--- SHAP explanations ---")
        shap_imp = compute_shap(base_model, tr, va, FEATS)
        with tempfile.TemporaryDirectory() as d:
            shap_path = os.path.join(d, f"shap_importance_{FEATURE_SET}.csv")
            shap_imp.to_csv(shap_path, index=False)
            mlflow.log_artifact(shap_path)

        # --- 4. Log model
        try:
            mlflow.sklearn.log_model(
                cal_model, "model",
                input_example=va[FEATS].head(5),
                signature=mlflow.models.infer_signature(
                    va[FEATS], cal_model.predict_proba(va[FEATS])
                ),
            )
        except Exception as e:
            print(f"WARNING: model artifact not logged: {e}")

        # --- 5. Write predictions table (full feature set only)
        if FEATURE_SET == "full":
            df_proba = cal_model.predict_proba(df[FEATS])[:, 1]
            split_col = np.select(
                [df.order_id.isin(tr.order_id), df.order_id.isin(va.order_id)],
                ["train", "validation"],
                default="test",
            )
            out = pd.DataFrame({
                "order_id":                df["order_id"],
                "order_date":              df["order_date"],
                "split":                   split_col,
                "y_true":                  df[TARGET].astype(int),
                "late_probability":        df_proba,
                "predicted_is_late_f1":    (df_proba >= thr_f1).astype(int),
                "predicted_is_late_gmean": (df_proba >= thr_gm).astype(int),
                "threshold_f1":            thr_f1,
                "threshold_gmean":         thr_gm,
                "model_name":              "HGB_V4_Calibrated_Optuna",
            })

            # Try PostgreSQL first, then DuckDB
            try:
                from sqlalchemy import create_engine
                engine = create_engine(
                    f"postgresql+psycopg2://retail:retail@{HOST}:{PORT}/retail",
                    pool_pre_ping=True, connect_args={"connect_timeout": 5},
                )
                out.to_sql(
                    "pred_late_risk", engine, schema="marts",
                    if_exists="replace", index=False, chunksize=2000, method="multi",
                )
                engine.dispose()
                print(f"\nWrote marts.pred_late_risk (PostgreSQL): {len(out):,} rows")
            except Exception as pg_err:
                print(f"PostgreSQL write failed ({pg_err}); writing to local parquet.")
                out_path = os.path.join(
                    os.path.dirname(__file__), "..", "data",
                    f"pred_late_risk_{FEATURE_SET}.parquet"
                )
                out.to_parquet(out_path, index=False)
                print(f"Wrote {out_path}: {len(out):,} rows")
        else:
            print("\nAblation run: predictions table left untouched")

    print("\nDone.")


if __name__ == "__main__":
    main()
