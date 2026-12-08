# 🛒 Retail Project — Full Analysis, ML Optimisation & AI Assistant

## Project Overview

This is a **full-stack retail analytics platform** built on the **Olist Brazilian e-commerce dataset** (∼100k orders, 2016–2018). The stack is:

```mermaid
flowchart LR
    A["📦 CSV Data\n(data/raw/)"] --> B["🐍 ingest.py\n(pandas → PostgreSQL)"]
    B --> C["🏗 dbt\nStaging → Marts"]
    C --> D["🧠 ML Model\ntrain_late_model.py"]
    C --> E["📊 Power BI\n(bi/retail.pbix)"]
    D --> F["📈 MLflow\nExperiment Tracking"]
    D --> G["🗄 marts.pred_late_risk\n(predictions table)"]
    H["⏰ Apache Airflow\n(daily DAG)"] --> B
    H --> C
    H --> D
```

### Directory Structure

| Path | Purpose |
|---|---|
| `data/raw/` | 9 Olist CSV datasets (customers, orders, items, payments, reviews, products, sellers, geolocation, translations) |
| `dbt_project/models/staging/` | 7 staging models — clean and type-cast raw tables |
| `dbt_project/models/marts/` | Dimension tables (customer, seller, product, date), fact tables (orders, items), and the ML feature store (`ml_late_features`) |
| `dbt_project/macros/entity_history.sql` | Point-in-time history macro (leak-free, O(n log n)) |
| `scripts/ingest.py` | CSV → PostgreSQL ingestor |
| `scripts/train_late_model.py` | **Original V3** ML training script |
| `scripts/train_late_model_v4.py` | **New V4 optimised** ML training script ✨ |
| `app/ai_assistant.py` | **New AI assistant** (Gradio + Gemini + DuckDB) ✨ |
| `dags/retail_pipeline.py` | Airflow DAG: daily ingest → dbt run → dbt test → ML train |
| `bi/retail.pbix` | Power BI dashboard |
| `mlflow.db` | Local MLflow tracking database |
| `warehouse.duckdb` | Local DuckDB copy of the warehouse |

---

## ML Model: Diagnosis of V3 Problems

The original `train_late_model.py` (V3) uses a `HistGradientBoostingClassifier` with a manual grid search. Here are the specific weaknesses found:

### 1. 🔴 Small, rigid hyperparameter grid
```python
# V3 — only 6 combinations, all defaults for other hyperparameters
GRID = [{"learning_rate": lr, "max_leaf_nodes": leaves}
        for lr in (0.04, 0.08) for leaves in (15, 31, 63)]
```
This misses critical parameters like `min_samples_leaf`, `l2_regularization`, and `max_features` (column subsampling). With only 6 points in a 5-dimensional space, the best config is very likely undiscovered.

### 2. 🔴 Single validation split = fragile evaluation
Using one fixed 70/15/15 chronological split means the reported metrics depend heavily on what fell into the test window. One unusual period (holiday spike, logistics disruption) can swing results ±5–10 points.

### 3. 🔴 Uncalibrated probabilities
HGB probabilities are not well-calibrated out of the box — they tend to cluster near 0 and 1. This distorts the threshold selection and PR-AUC score.

### 4. 🔴 No local fallback
The script hard-crashes if PostgreSQL is not running. During development (no Docker), this means you can never iterate.

### 5. 🔴 Feature importance via permutation only
Permutation importance is slow and noisy. SHAP TreeExplainer is both faster and more faithful for tree models.

### 6. 🔴 Single threshold strategy (max-F1 only)
In an imbalanced classification problem (~10–15% late rate), max-F1 alone is not always optimal. Depending on the business cost (false alarm vs. missed late delivery), G-mean or precision@recall targets may be preferable.

### 7. 🟡 Feature importance from V3 (feature_importance.csv)

| Rank | Feature | Permutation importance |
|------|---------|------------------------|
| 1 | `estimated_days` | **0.1294** — strongest signal |
| 2 | `customer_state` | **0.1069** — geography dominates |
| 3 | `freight` | 0.0201 |
| 4 | `same_state` | 0.0115 |
| 5 | `category` | 0.0068 |
| 6 | `seller_state` | 0.0065 |
| 7-10 | `n_items`, `price`, `weight_g`, `purchase_dow` | small |
| 11 | `purchase_month` | **-0.0146** (harmful — noise) |

> [!NOTE]
> The history features (seller_late_rate, route_late_rate, slack_vs_route, etc.) do NOT appear because V3's feature_importance.csv was generated with the **base feature set only**. The V4 script will produce full SHAP importances including history features, which are expected to be the strongest signals.

---

## V4 Optimisation: What Changed

### Summary of improvements

| Area | V3 | V4 |
|------|----|----|
| Hyperparameter search | Manual grid (6 configs) | Optuna Bayesian optimisation (30 trials default, configurable) |
| Parameters tuned | `learning_rate`, `max_leaf_nodes` | + `min_samples_leaf`, `l2_regularization`, `max_features` |
| Validation | Single 70/15/15 split | + 3-fold expanding-window time-series CV |
| Probabilities | Raw HGB | Isotonic calibration (`CalibratedClassifierCV`) |
| Threshold | max-F1 on validation | max-F1 **and** G-mean (Youden's J) — both logged |
| Feature importance | Permutation (slow, noisy) | **SHAP TreeExplainer** (fast, faithful) |
| Local dev fallback | Crashes without PostgreSQL | Falls back to `warehouse.duckdb` automatically |
| MLflow | Metrics + params | + SHAP CSV, model signature, input example |
| Predictions table | `predicted_is_late` | + `predicted_is_late_gmean`, both thresholds stored |



## AI Assistant: Architecture & Usage

### Architecture

```mermaid
flowchart TD
    U["👤 User\n(browser)"] --> G["🖥 Gradio UI\napp/ai_assistant.py"]
    G --> LLM["🤖 Gemini 1.5 Flash\n(SQL generation + interpretation)"]
    G --> DB["🗄 DuckDB\nwarehouse.duckdb"]
    LLM --> SQL["SQL query"]
    SQL --> DB
    DB --> RES["Query result"]
    RES --> LLM
    LLM --> G
```

### How to run the assistant

```bash
# 1. Install dependencies
pip install -r app/requirements.txt

# 2. Set your Gemini API key (get one free at https://aistudio.google.com)
set GEMINI_API_KEY=your_key_here        # Windows
# export GEMINI_API_KEY=your_key_here  # Linux/Mac

# 3. Launch
python app/ai_assistant.py
# → opens at http://localhost:7860
```

> [!TIP]
> The assistant works **without an API key** in rule-based mode — it can answer basic KPI questions using pre-canned SQL. Set the key to unlock full natural-language Q&A.

### Example questions the assistant can answer

- *"What is the overall late delivery rate?"*
- *"Which seller states have the highest late rate?"*
- *"Show me the top 10 product categories by revenue."*
- *"What is the late delivery risk for order `abc123`?"*
- *"Which routes (seller → customer state) are most risky?"*
- *"How has the late rate changed month by month?"*
- *"What features drive the prediction model most?"*
- *"What is the average review score for late vs on-time orders?"*

---

## How to Run the V4 Model

```bash
# Option A: PostgreSQL running (Docker Compose)
docker-compose up -d
python scripts/train_late_model_v4.py

# Option B: Local DuckDB only (no Docker needed)
python scripts/train_late_model_v4.py
# → auto-detects warehouse.duckdb

# Option C: Ablation (base features only)
set FEATURE_SET=base
python scripts/train_late_model_v4.py

# More Optuna trials for better results
set N_TRIALS=100
python scripts/train_late_model_v4.py
```

MLflow results are stored in `mlflow.db`. View them with:
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
# → http://localhost:5000
```

---

## Next Steps &  Improvements


### Medium-term
- [ ] **Add review-score prediction**: a second model predicting `review_score <= 2` (bad review) would complement late delivery risk
- [ ] **Real-time scoring API**: wrap the calibrated model in a FastAPI endpoint so the Power BI report can call it live
- [ ] **Drift monitoring**: log the weekly average `late_probability` to MLflow to detect distribution shift


### Long-term
- [ ] **Online learning**: as new orders arrive daily, retrain on a rolling window
- [ ] **Multi-label model**: simultaneously predict late delivery AND bad review
- [ ] **Customer-facing alerts**: if `late_probability > 0.7`, proactively email the customer
