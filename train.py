from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
from catboost import CatBoostClassifier, Pool


# Standard Telco schema (after dropping customerID; excluding Churn text + ChurnFlag target)
CAT_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

NUM_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]

ADDON_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "MultipleLines",
]

BEST_PARAMS = {
    "bootstrap_type": "Bernoulli",
    "learning_rate": 0.10318761275415846,
    "depth": 8,
    "l2_leaf_reg": 11.43462550640388,
    "random_strength": 1.169161354241119,
    "border_count": 144,
    "subsample": 0.8207925672652319,
}


def load_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    # target
    df["ChurnFlag"] = (df["Churn"] == "Yes").astype(int)

    # Clean TotalCharges (often blank strings)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.loc[(df["tenure"] == 0) & (df["TotalCharges"].isna()), "TotalCharges"] = 0.0

    # Drop ID
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    return df


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    # count add-ons that are exactly "Yes"
    X["YesAddonCount"] = 0
    for c in ADDON_COLS:
        X["YesAddonCount"] += (X[c].astype("string") == "Yes").astype(int)
    return X


def main() -> None:
    root = Path(".")
    csv_path = root / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found at: {csv_path.resolve()}")

    df = load_data(csv_path)

    X = df.drop(columns=["Churn", "ChurnFlag"])
    y = df["ChurnFlag"]

    # Feature engineering
    X = add_features(X)

    # Cast categoricals to string + fill
    X[CAT_FEATURES] = X[CAT_FEATURES].astype("string").fillna("Missing")

    # Train/val split
    X_tr, X_va, y_tr, y_va = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    cat_idx = [X.columns.get_loc(c) for c in CAT_FEATURES]
    tr_pool = Pool(X_tr, y_tr, cat_features=cat_idx)
    va_pool = Pool(X_va, y_va, cat_features=cat_idx)

    model = CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="Logloss",      # GPU-friendly for early stopping
        custom_metric=["AUC"],      # tracked (computed on CPU)
        iterations=20000,
        auto_class_weights="Balanced",
        task_type="GPU",
        devices="0",
        random_seed=42,
        verbose=200,
        **BEST_PARAMS,
    )

    model.fit(tr_pool, eval_set=va_pool, use_best_model=True, early_stopping_rounds=300)

    p = model.predict_proba(va_pool)[:, 1]
    metrics = {
        "best_iteration": int(model.get_best_iteration()),
        "roc_auc": float(roc_auc_score(y_va, p)),
        "pr_auc": float(average_precision_score(y_va, p)),
    }

    # Save artifacts
    out_dir = root / "models"
    out_dir.mkdir(exist_ok=True)

    model_path = out_dir / "catboost_telco_final.cbm"
    meta_path = out_dir / "artifact_meta.json"
    metrics_path = out_dir / "metrics.json"

    model.save_model(str(model_path))

    meta = {
        "model_type": "catboost",
        "cat_features": CAT_FEATURES,
        "num_features": NUM_FEATURES,
        "addon_cols": ADDON_COLS,
        "feature_order": list(X.columns),  # includes YesAddonCount
        "best_params": BEST_PARAMS,
        "csv_filename": csv_path.name,
        "random_state": 42,
        "test_size": 0.2,
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    metrics_path.write_text(json.dumps(metrics, indent=2))

    print("Saved:")
    print(" -", model_path)
    print(" -", meta_path)
    print(" -", metrics_path)
    print("Metrics:", metrics)


if __name__ == "__main__":
    main()
