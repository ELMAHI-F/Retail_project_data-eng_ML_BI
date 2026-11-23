
# ============================================================
# RETAIL LATE DELIVERY PREDICTION - V2
#
# Models:
#   1. Logistic Regression (baseline)
#   2. HistGradientBoostingClassifier (V2)
#
# Improvements:
#   - Chronological date-based train/validation/test split
#   - Numeric + One-Hot categorical features for baseline
#   - Native categorical features for HGB
#   - HGB iteration selection using validation PR-AUC
#   - warm_start instead of staged_predict_proba
#   - Classification threshold selected on validation data
#   - Evaluation on untouched test data
#   - Permutation feature importance
#   - MLflow experiment tracking
#   - PostgreSQL prediction output
# ============================================================

import os
import math
import tempfile
import warnings

import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn

from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression

from sklearn.ensemble import HistGradientBoostingClassifier

from sklearn.inspection import permutation_importance

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    precision_recall_curve,
)

warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURATION
# ============================================================

RANDOM_STATE = 42

# PostgreSQL connection
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = int(os.getenv("DB_PORT", "5433"))
DB_NAME = os.getenv("DB_NAME", "retail")
DB_USER = os.getenv("DB_USER", "retail")
DB_PASSWORD = os.getenv("DB_PASSWORD", "retail")

# MLflow
MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://localhost:5000"
)

EXPERIMENT_NAME = "retail_late_delivery_v2"

SOURCE_TABLE = "marts.ml_late_features"
PREDICTION_TABLE = "marts.pred_late_risk"

# Chronological split
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

# HGB parameters
HGB_MAX_ITER = 500
HGB_STEP = 25
HGB_PATIENCE = 5
HGB_MIN_DELTA = 0.00001

HGB_LEARNING_RATE = 0.06
HGB_MAX_LEAF_NODES = 31
HGB_MIN_SAMPLES_LEAF = 30
HGB_L2_REGULARIZATION = 1.0

# Permutation importance
PERMUTATION_REPEATS = 5


# ============================================================
# 2. FEATURE DEFINITIONS
# ============================================================

NUM_FEATURES = [
    "purchase_dow",
    "purchase_month",
    "purchase_week",
    "estimated_days",
    "price",
    "freight",
    "n_items",
    "weight_g",
    "n_sellers",
    "n_categories",
    "freight_to_price_ratio",
    "avg_item_weight_g",
    "seller_state_count",
    "same_state_seller_ratio",
    "seller_late_rate_avg",
    "seller_late_rate_max",
    "seller_avg_delivery_days",
    "seller_history_orders_avg",
    "category_late_rate_avg",
    "category_late_rate_max",
    "category_avg_delivery_days",
    "category_history_orders_avg",
]

CAT_FEATURES = [
    "customer_state",
    "main_seller_state",
    "main_category",
]

FEATURES = NUM_FEATURES + CAT_FEATURES

TARGET = "label_is_late"

REQUIRED_COLUMNS = [
    "order_id",
    "order_date",
    TARGET,
] + FEATURES


# ============================================================
# 3. DATABASE CONNECTION
# ============================================================

db_url = URL.create(
    drivername="postgresql+psycopg2",
    username=DB_USER,
    password=DB_PASSWORD,
    host=DB_HOST,
    port=DB_PORT,
    database=DB_NAME,
)

engine = create_engine(
    db_url,
    pool_pre_ping=True
)


# ============================================================
# 4. LOAD DATA
# ============================================================

def load_data():

    print("\n[1/9] Loading data from PostgreSQL...")

    query = f"""
        SELECT
            {", ".join(REQUIRED_COLUMNS)}
        FROM {SOURCE_TABLE}
        WHERE {TARGET} IS NOT NULL
    """

    with engine.connect() as connection:
        df = pd.read_sql(
            text(query),
            connection
        )

    if df.empty:
        raise ValueError(
            f"No labeled rows found in {SOURCE_TABLE}."
        )

    # Verify required columns
    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    # Convert dates
    df["order_date"] = pd.to_datetime(
        df["order_date"],
        errors="coerce"
    )

    # Convert target
    df[TARGET] = pd.to_numeric(
        df[TARGET],
        errors="coerce"
    )

    df = df.dropna(
        subset=["order_id", "order_date", TARGET]
    ).copy()

    # Validate target
    if not df[TARGET].isin([0, 1]).all():
        raise ValueError(
            "Target must contain only 0 and 1."
        )

    df[TARGET] = df[TARGET].astype(int)

    if df[TARGET].nunique() != 2:
        raise ValueError(
            "Dataset must contain both target classes."
        )

    # Verify order uniqueness
    if df["order_id"].duplicated().any():

        duplicate_count = int(
            df["order_id"].duplicated().sum()
        )

        raise ValueError(
            f"Found {duplicate_count} duplicate order IDs. "
            "Fix ml_late_features before training."
        )

    # Chronological sorting
    df = df.sort_values(
        ["order_date", "order_id"]
    ).reset_index(drop=True)

    print(f"Total rows: {len(df):,}")

    print(
        f"Unique orders: "
        f"{df['order_id'].nunique():,}"
    )

    print(
        f"Late delivery rate: "
        f"{df[TARGET].mean():.2%}"
    )

    print(
        f"Date range: "
        f"{df['order_date'].min().date()} "
        f"to {df['order_date'].max().date()}"
    )

    return df


# ============================================================
# 5. CHRONOLOGICAL SPLIT
# ============================================================

def chronological_split(df):

    print("\n[2/9] Creating chronological split...")

    unique_dates = np.array(
        sorted(df["order_date"].unique())
    )

    n_dates = len(unique_dates)

    if n_dates < 3:
        raise ValueError(
            "Not enough unique dates for splitting."
        )

    train_end = int(n_dates * TRAIN_RATIO)

    validation_end = int(
        n_dates * (
            TRAIN_RATIO + VALIDATION_RATIO
        )
    )

    train_dates = unique_dates[:train_end]

    validation_dates = unique_dates[
        train_end:validation_end
    ]

    test_dates = unique_dates[
        validation_end:
    ]

    train_df = df[
        df["order_date"].isin(train_dates)
    ].copy()

    validation_df = df[
        df["order_date"].isin(validation_dates)
    ].copy()

    test_df = df[
        df["order_date"].isin(test_dates)
    ].copy()

    partitions = {
        "Train": train_df,
        "Validation": validation_df,
        "Test": test_df,
    }

    for name, part in partitions.items():

        if part.empty:
            raise ValueError(
                f"{name} partition is empty."
            )

        if part[TARGET].nunique() != 2:
            raise ValueError(
                f"{name} partition does not contain "
                "both classes. Adjust the split or "
                "investigate the dataset."
            )

        print(
            f"{name:12} | "
            f"{len(part):,} rows | "
            f"{part['order_date'].min().date()} -> "
            f"{part['order_date'].max().date()} | "
            f"Late rate: {part[TARGET].mean():.2%}"
        )

    # Check date separation
    assert (
        train_df["order_date"].max()
        < validation_df["order_date"].min()
    )

    assert (
        validation_df["order_date"].max()
        < test_df["order_date"].min()
    )

    return train_df, validation_df, test_df


# ============================================================
# 6. FEATURE PREPARATION
# ============================================================

def prepare_features(
    train_df,
    validation_df,
    test_df,
    df
):

    print("\n[3/9] Preparing features...")

    all_partitions = [
        train_df,
        validation_df,
        test_df,
        df
    ]

    # Numeric features
    for col in NUM_FEATURES:

        for part in all_partitions:

            part[col] = pd.to_numeric(
                part[col],
                errors="coerce"
            )

            # Replace infinity with NaN
            part[col] = part[col].replace(
                [np.inf, -np.inf],
                np.nan
            )

    # Categorical features
    for col in CAT_FEATURES:

        for part in all_partitions:

            part[col] = (
                part[col]
                .astype("string")
                .fillna("__MISSING__")
                .astype(str)
            )

    # Learn category vocabulary from training data only
    for col in CAT_FEATURES:

        levels = sorted(
            train_df[col].unique().tolist()
        )

        if len(levels) > 255:

            raise ValueError(
                f"{col} has {len(levels)} categories. "
                "HGB supports at most 255 categories "
                "with the default max_bins."
            )

        for part in all_partitions:

            part[col] = pd.Categorical(
                part[col],
                categories=levels
            )

    return (
        train_df,
        validation_df,
        test_df,
        df
    )


# ============================================================
# 7. THRESHOLD SELECTION AND METRICS
# ============================================================

def select_threshold(y_true, probabilities):

    precision, recall, thresholds = (
        precision_recall_curve(
            y_true,
            probabilities
        )
    )

    if len(thresholds) == 0:
        return 0.5

    # Remove final precision/recall point:
    # it does not have a corresponding threshold.
    precision = precision[:-1]
    recall = recall[:-1]

    denominator = precision + recall

    f1_values = np.divide(
        2 * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator != 0
    )

    best_index = int(
        np.argmax(f1_values)
    )

    return float(
        thresholds[best_index]
    )


def calculate_metrics(
    y_true,
    probabilities,
    threshold
):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    # Precision among the 10% highest-risk orders
    k = max(
        1,
        math.ceil(len(probabilities) * 0.10)
    )

    top_indices = np.argsort(
        probabilities
    )[-k:]

    precision_top_10 = float(
        np.asarray(y_true)[top_indices].mean()
    )

    return {

        "roc_auc": float(
            roc_auc_score(
                y_true,
                probabilities
            )
        ),

        "pr_auc": float(
            average_precision_score(
                y_true,
                probabilities
            )
        ),

        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "f1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "precision_top_10pct": precision_top_10,

        "threshold": float(threshold),
    }


def print_metrics(name, metrics):

    print(f"\n{name} RESULTS")

    print("-" * 45)

    for metric, value in metrics.items():

        print(
            f"{metric:25}: {value:.4f}"
        )


# ============================================================
# 8. LOGISTIC REGRESSION BASELINE
# ============================================================

def train_baseline(
    train_df,
    validation_df,
    test_df
):

    print(
        "\n[4/9] Training Logistic Regression baseline..."
    )

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                )
            ),
            (
                "scaler",
                StandardScaler()
            ),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                )
            ),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore"
                )
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                NUM_FEATURES
            ),
            (
                "categorical",
                categorical_pipeline,
                CAT_FEATURES
            ),
        ]
    )

    baseline = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE
                )
            ),
        ]
    )

    X_train = train_df[FEATURES]
    y_train = train_df[TARGET]

    X_val = validation_df[FEATURES]
    y_val = validation_df[TARGET]

    X_test = test_df[FEATURES]
    y_test = test_df[TARGET]

    baseline.fit(
        X_train,
        y_train
    )

    # Threshold selected using validation data
    val_probabilities = baseline.predict_proba(
        X_val
    )[:, 1]

    baseline_threshold = select_threshold(
        y_val,
        val_probabilities
    )

    # Evaluate on test data
    test_probabilities = baseline.predict_proba(
        X_test
    )[:, 1]

    baseline_metrics = calculate_metrics(
        y_test,
        test_probabilities,
        baseline_threshold
    )

    print_metrics(
        "LOGISTIC REGRESSION",
        baseline_metrics
    )

    return (
        baseline,
        baseline_threshold,
        baseline_metrics
    )


# ============================================================
# 9. HISTOGRAM GRADIENT BOOSTING - V2
# ============================================================

def train_hgb(
    train_df,
    validation_df,
    test_df
):

    print(
        "\n[5/9] Training HistGradientBoostingClassifier..."
    )

    X_train = train_df[FEATURES]
    y_train = train_df[TARGET]

    X_val = validation_df[FEATURES]
    y_val = validation_df[TARGET]

    X_test = test_df[FEATURES]
    y_test = test_df[TARGET]

    # warm_start lets us increase max_iter progressively
    # while retaining the already-trained iterations.

    candidate_model = HistGradientBoostingClassifier(

        learning_rate=HGB_LEARNING_RATE,

        max_iter=HGB_STEP,

        max_leaf_nodes=HGB_MAX_LEAF_NODES,

        min_samples_leaf=HGB_MIN_SAMPLES_LEAF,

        l2_regularization=HGB_L2_REGULARIZATION,

        categorical_features="from_dtype",

        early_stopping=False,

        warm_start=True,

        random_state=RANDOM_STATE
    )

    best_iteration = HGB_STEP
    best_validation_ap = -1.0

    iterations_without_improvement = 0

    print(
        "\nSelecting best iteration using validation PR-AUC..."
    )

    iteration_values = list(
        range(
            HGB_STEP,
            HGB_MAX_ITER + 1,
            HGB_STEP
        )
    )

    if iteration_values[-1] != HGB_MAX_ITER:
        iteration_values.append(HGB_MAX_ITER)

    for iteration in iteration_values:

        candidate_model.set_params(
            max_iter=iteration
        )

        candidate_model.fit(
            X_train,
            y_train
        )

        probabilities = candidate_model.predict_proba(
            X_val
        )[:, 1]

        validation_ap = average_precision_score(
            y_val,
            probabilities
        )

        print(
            f"Iteration {iteration:3d} | "
            f"Validation PR-AUC: {validation_ap:.4f}"
        )

        if validation_ap > (
            best_validation_ap + HGB_MIN_DELTA
        ):

            best_validation_ap = validation_ap
            best_iteration = iteration

            iterations_without_improvement = 0

        else:

            iterations_without_improvement += 1

        if (
            iterations_without_improvement
            >= HGB_PATIENCE
        ):

            print(
                "Stopping iteration search: "
                "validation PR-AUC has stopped improving."
            )

            break

    print(
        f"\nBest iteration: {best_iteration}"
    )

    print(
        f"Best validation PR-AUC: "
        f"{best_validation_ap:.4f}"
    )

    # Train final HGB model with the selected iteration count
    model = HistGradientBoostingClassifier(

        learning_rate=HGB_LEARNING_RATE,

        max_iter=best_iteration,

        max_leaf_nodes=HGB_MAX_LEAF_NODES,

        min_samples_leaf=HGB_MIN_SAMPLES_LEAF,

        l2_regularization=HGB_L2_REGULARIZATION,

        categorical_features="from_dtype",

        early_stopping=False,

        random_state=RANDOM_STATE
    )

    model.fit(
        X_train,
        y_train
    )

    # Threshold selection on validation only
    val_probabilities = model.predict_proba(
        X_val
    )[:, 1]

    threshold = select_threshold(
        y_val,
        val_probabilities
    )

    print(
        f"Selected validation threshold: {threshold:.4f}"
    )

    # Final test evaluation
    test_probabilities = model.predict_proba(
        X_test
    )[:, 1]

    test_metrics = calculate_metrics(
        y_test,
        test_probabilities,
        threshold
    )

    print_metrics(
        "HIST GRADIENT BOOSTING V2",
        test_metrics
    )

    return (
        model,
        best_iteration,
        best_validation_ap,
        threshold,
        test_metrics
    )


# ============================================================
# 10. PERMUTATION FEATURE IMPORTANCE
# ============================================================

def calculate_feature_importance(
    model,
    validation_df
):

    print(
        "\n[6/9] Calculating permutation importance..."
    )

    X_val = validation_df[FEATURES]
    y_val = validation_df[TARGET]

    result = permutation_importance(

        model,

        X_val,

        y_val,

        scoring="average_precision",

        n_repeats=PERMUTATION_REPEATS,

        random_state=RANDOM_STATE,

        n_jobs=-1
    )

    importance_df = pd.DataFrame({

        "feature": FEATURES,

        "importance_mean": result.importances_mean,

        "importance_std": result.importances_std

    })

    importance_df = importance_df.sort_values(
        "importance_mean",
        ascending=False
    ).reset_index(drop=True)

    print("\nTOP 15 FEATURES")

    print(
        importance_df.head(15).to_string(
            index=False
        )
    )

    return importance_df


# ============================================================
# 11. SAVE PREDICTIONS TO POSTGRESQL
# ============================================================

def save_predictions(
    model,
    threshold,
    df,
    train_df,
    validation_df,
    test_df
):

    print(
        "\n[7/9] Generating predictions..."
    )

    probabilities = model.predict_proba(
        df[FEATURES]
    )[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    # Identify chronological partition
    train_ids = set(
        train_df["order_id"]
    )

    validation_ids = set(
        validation_df["order_id"]
    )

    test_ids = set(
        test_df["order_id"]
    )

    def get_partition(order_id):

        if order_id in train_ids:
            return "train"

        if order_id in validation_ids:
            return "validation"

        if order_id in test_ids:
            return "test"

        return "unknown"

    output = pd.DataFrame({

        "order_id": df["order_id"],

        "order_date": df["order_date"],

        "split": df["order_id"].map(
            get_partition
        ),

        "y_true": df[TARGET].astype(int),

        "late_probability": probabilities,

        "predicted_is_late": predictions,

        "classification_threshold": threshold,

        "model_name": "HistGradientBoosting_V2"

    })

    # Save predictions
    # WARNING: replace overwrites the existing prediction table.
    output.to_sql(

        name="pred_late_risk",

        con=engine,

        schema="marts",

        if_exists="replace",

        index=False,

        chunksize=2000,

        method="multi"

    )

    print(
        f"Saved {len(output):,} predictions "
        f"to {PREDICTION_TABLE}"
    )

    return output


# ============================================================
# 12. MLFLOW TRACKING
# ============================================================

def log_to_mlflow(
    model,
    best_iteration,
    best_validation_ap,
    threshold,
    metrics,
    baseline_metrics,
    importance_df
):

    print(
        "\n[8/9] Logging experiment to MLflow..."
    )

    mlflow.set_tracking_uri(
        MLFLOW_TRACKING_URI
    )

    mlflow.set_experiment(
        EXPERIMENT_NAME
    )

    with mlflow.start_run(
        run_name="HGB_V2"
    ):

        # Parameters
        mlflow.log_params({

            "model": "HistGradientBoostingClassifier",

            "max_iter_selected": best_iteration,

            "max_iter_candidates": HGB_MAX_ITER,

            "learning_rate": HGB_LEARNING_RATE,

            "max_leaf_nodes": HGB_MAX_LEAF_NODES,

            "min_samples_leaf": HGB_MIN_SAMPLES_LEAF,

            "l2_regularization": HGB_L2_REGULARIZATION,

            "train_ratio": TRAIN_RATIO,

            "validation_ratio": VALIDATION_RATIO,

            "test_ratio": TEST_RATIO,

            "threshold_selection": "validation_max_f1",

            "iteration_selection": "validation_average_precision",

            "numeric_features": len(NUM_FEATURES),

            "categorical_features": len(CAT_FEATURES),

        })

        # Validation metric
        mlflow.log_metric(
            "best_validation_pr_auc",
            best_validation_ap
        )

        mlflow.log_metric(
            "classification_threshold",
            threshold
        )

        # HGB test metrics
        for key, value in metrics.items():

            mlflow.log_metric(
                f"hgb_test_{key}",
                value
            )

        # Baseline test metrics
        for key, value in baseline_metrics.items():

            mlflow.log_metric(
                f"baseline_test_{key}",
                value
            )

        # Log HGB model
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="hgb_model"
        )

        # Feature importance CSV
        with tempfile.TemporaryDirectory() as temp_dir:

            importance_path = os.path.join(
                temp_dir,
                "feature_importance.csv"
            )

            importance_df.to_csv(
                importance_path,
                index=False
            )

            mlflow.log_artifact(
                importance_path
            )

        print(
            "MLflow run ID:",
            mlflow.active_run().info.run_id
        )

    print("MLflow logging completed.")


# ============================================================
# 13. FINAL COMPARISON
# ============================================================

def print_comparison(
    baseline_metrics,
    hgb_metrics
):

    print(
        "\n[9/9] FINAL MODEL COMPARISON"
    )

    comparison = pd.DataFrame([

        {
            "model": "Logistic Regression",
            **baseline_metrics
        },

        {
            "model": "HistGradientBoosting V2",
            **hgb_metrics
        }

    ])

    print(
        comparison.to_string(
            index=False
        )
    )

    print("\nComparison completed.")


# ============================================================
# 14. MAIN
# ============================================================

def main():

    print("=" * 65)

    print(
        "RETAIL LATE DELIVERY PREDICTION - V2"
    )

    print("=" * 65)

    # 1. Load data
    df = load_data()

    # 2. Chronological split
    (
        train_df,
        validation_df,
        test_df
    ) = chronological_split(df)

    # 3. Prepare features
    (
        train_df,
        validation_df,
        test_df,
        df
    ) = prepare_features(
        train_df,
        validation_df,
        test_df,
        df
    )

    # 4. Logistic Regression baseline
    (
        baseline,
        baseline_threshold,
        baseline_metrics
    ) = train_baseline(
        train_df,
        validation_df,
        test_df
    )

    # 5. HGB V2
    (
        model,
        best_iteration,
        best_validation_ap,
        threshold,
        hgb_metrics
    ) = train_hgb(
        train_df,
        validation_df,
        test_df
    )

    # 6. Feature importance
    importance_df = calculate_feature_importance(
        model,
        validation_df
    )

    # 7. Save predictions
    output = save_predictions(
        model,
        threshold,
        df,
        train_df,
        validation_df,
        test_df
    )

    # 8. MLflow
    log_to_mlflow(
        model,
        best_iteration,
        best_validation_ap,
        threshold,
        hgb_metrics,
        baseline_metrics,
        importance_df
    )

    # 9. Compare models
    print_comparison(
        baseline_metrics,
        hgb_metrics
    )

    print("\n" + "=" * 65)

    print(
        "V2 TRAINING COMPLETED SUCCESSFULLY"
    )

    print("=" * 65)


# ============================================================
# 15. EXECUTION
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except Exception as error:

        print("\nTRAINING FAILED")

        print(f"Error: {error}")

        raise

    finally:

        engine.dispose()
