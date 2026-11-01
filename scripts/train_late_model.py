import os
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from sqlalchemy import create_engine
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# MODEL=hgb (default, scikit-learn) or MODEL=lgbm (LightGBM)
MODEL = os.getenv("MODEL", "hgb").lower()

host = os.getenv("WAREHOUSE_HOST", "localhost")
port = os.getenv("WAREHOUSE_PORT", "5433")
engine = create_engine(f"postgresql+psycopg2://retail:retail@{host}:{port}/retail")

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
mlflow.set_experiment("late_delivery")

# ---------- data ----------
df = pd.read_sql("select * from marts.ml_late_features order by order_date, order_id", engine)
df["same_state"] = df["same_state"].astype(int)

NUM = ["purchase_dow", "purchase_month", "estimated_days", "price",
       "freight", "n_items", "weight_g", "same_state"]
CAT = ["customer_state", "seller_state", "category"]
TARGET = "label_is_late"
FEATS = NUM + CAT
df[TARGET] = df[TARGET].astype("int32")
for c in NUM:
    df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
for c in CAT:
    df[c] = df[c].astype("category")

# ---------- time-based split: 70% train / 15% validation / 15% test ----------
n = len(df)
i1, i2 = int(n * 0.70), int(n * 0.85)
train, valid, test = df.iloc[:i1], df.iloc[i1:i2], df.iloc[i2:]
y_train = train[TARGET].to_numpy(dtype=np.int32)
y_valid = valid[TARGET].to_numpy(dtype=np.int32)
y_test = test[TARGET].to_numpy(dtype=np.int32)
print(f"model: {MODEL}")
print(f"train {len(train)} ({train.order_date.min()} to {train.order_date.max()})")
print(f"valid {len(valid)} | test {len(test)} ({test.order_date.min()} to {test.order_date.max()})")
print(f"late rate: train {y_train.mean():.3f}, test {y_test.mean():.3f}")


def top_decile_precision(y, p):
    k = max(1, int(len(y) * 0.10))
    idx = np.argsort(-p)[:k]
    return float(np.mean(y[idx]))


def evaluate(y, p, thr):
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    return {
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "precision": tp / max(1, int(pred.sum())),
        "recall": tp / max(1, int(y.sum())),
        "precision_top10pct": top_decile_precision(y, p),
    }


def best_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
    return float(thr[np.argmax(f1)])


def fit_hgb():
    probe = HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=400, max_leaf_nodes=31, min_samples_leaf=50,
        l2_regularization=1.0, categorical_features="from_dtype",
        early_stopping=False, random_state=42)
    probe.fit(train[FEATS], y_train)
    aucs = [roc_auc_score(y_valid, p[:, 1]) for p in probe.staged_predict_proba(valid[FEATS])]
    best = int(np.argmax(aucs)) + 1          # best iteration chosen on the validation period
    final = clone(probe).set_params(max_iter=best)
    final.fit(train[FEATS], y_train)
    imp = permutation_importance(final, valid[FEATS], y_valid, scoring="roc_auc",
                                 n_repeats=3, random_state=42, n_jobs=1)
    importance = pd.DataFrame({"feature": FEATS, "importance": imp.importances_mean})
    return final, best, importance


def fit_lgbm():
    import lightgbm as lgb
    model = lgb.LGBMClassifier(
        n_estimators=1000, learning_rate=0.05, num_leaves=31, min_child_samples=50,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1)
    model.fit(train[FEATS], y_train, eval_set=[(valid[FEATS], y_valid)], eval_metric="auc",
              callbacks=[lgb.early_stopping(50, verbose=False)])
    importance = pd.DataFrame({"feature": FEATS,
                               "importance": model.booster_.feature_importance("gain")})
    return model, model.best_iteration_, importance


with mlflow.start_run(run_name=f"baseline_vs_{MODEL}"):
    mlflow.log_param("model_type", MODEL)
    mlflow.log_param("features_numeric", ",".join(NUM))
    mlflow.log_param("features_categorical", ",".join(CAT))
    mlflow.log_metric("test_base_rate", float(y_test.mean()))

    # ----- baseline: logistic regression on numeric features -----
    base = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=1000, class_weight="balanced"))
    base.fit(train[NUM], y_train)
    b_thr = best_f1_threshold(y_valid, base.predict_proba(valid[NUM])[:, 1])
    b = evaluate(y_test, base.predict_proba(test[NUM])[:, 1], b_thr)
    for k, v in b.items():
        mlflow.log_metric(f"baseline_{k}", v)
    print("\nBASELINE:", {k: round(v, 3) for k, v in b.items()}, flush=True)

    # ----- main model -----
    model, best_iter, imp = fit_hgb() if MODEL == "hgb" else fit_lgbm()
    mlflow.log_param("best_iteration", int(best_iter))

    p_valid = model.predict_proba(valid[FEATS])[:, 1]
    thr = best_f1_threshold(y_valid, p_valid)
    mlflow.log_metric("threshold", thr)
    m = evaluate(y_test, model.predict_proba(test[FEATS])[:, 1], thr)
    for k, v in m.items():
        mlflow.log_metric(f"{MODEL}_{k}", v)
    print(f"{MODEL.upper()}:", {k: round(v, 3) for k, v in m.items()}, flush=True)

    imp = imp.sort_values("importance", ascending=False)
    imp.to_csv("feature_importance.csv", index=False)
    mlflow.log_artifact("feature_importance.csv")
    print("\nTop features:\n", imp.head(8).to_string(index=False))

    try:
        mlflow.sklearn.log_model(model, "model")
    except Exception as e:
        print("WARNING: could not log the model artifact:", e)

    # ----- write predictions back to the warehouse -----
    out = df[["order_id", "order_date"]].copy()
    out["late_probability"] = model.predict_proba(df[FEATS])[:, 1]
    out["predicted_late"] = (out["late_probability"] >= thr).astype(int)
    out["actual_late"] = df[TARGET].values
    out["split"] = np.where(df.index < i1, "train", np.where(df.index < i2, "valid", "test"))
    out.to_sql("pred_late_risk", engine, schema="marts", if_exists="replace",
               index=False, chunksize=10000)
    print(f"\nwrote marts.pred_late_risk: {len(out)} rows")