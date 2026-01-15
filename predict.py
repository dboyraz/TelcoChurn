from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Union

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier


Record = Dict[str, Any]
Payload = Union[Record, List[Record]]


def load_artifacts(models_dir: Path = Path("models")):
    model_path = models_dir / "catboost_telco_final.cbm"
    meta_path = models_dir / "artifact_meta.json"

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path.resolve()}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Meta not found: {meta_path.resolve()}")

    meta = json.loads(meta_path.read_text())

    model = CatBoostClassifier()
    model.load_model(str(model_path))

    return model, meta


def _to_dataframe(payload: Payload) -> pd.DataFrame:
    if isinstance(payload, dict):
        return pd.DataFrame([payload])
    if isinstance(payload, list) and all(isinstance(x, dict) for x in payload):
        return pd.DataFrame(payload)
    raise ValueError("Input must be a dict (single record) or a list of dicts.")


def preprocess(df_in: pd.DataFrame, meta: dict) -> pd.DataFrame:
    df = df_in.copy()

    # Ensure all required raw features exist (except engineered)
    required = [c for c in meta["feature_order"] if c != "YesAddonCount"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required fields: {missing}")

    # Keep only relevant columns (ignore extras)
    df = df[required]

    # Clean TotalCharges
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.loc[(df["tenure"].astype(float) == 0) & (df["TotalCharges"].isna()), "TotalCharges"] = 0.0

    # Add YesAddonCount
    df["YesAddonCount"] = 0
    for c in meta["addon_cols"]:
        df["YesAddonCount"] += (df[c].astype("string") == "Yes").astype(int)

    # Cast categoricals
    cat_feats = meta["cat_features"]
    df[cat_feats] = df[cat_feats].astype("string").fillna("Missing")

    # Reorder columns exactly as training
    df = df[meta["feature_order"]]
    return df


def predict(payload: Payload) -> Dict[str, Any]:
    model, meta = load_artifacts()
    df_raw = _to_dataframe(payload)
    df = preprocess(df_raw, meta)

    proba = model.predict_proba(df)[:, 1]
    pred = (proba >= 0.5).astype(int)

    return {
        "predictions": pred.tolist(),
        "probabilities": proba.tolist(),
        "threshold": 0.5,
        "n": int(len(df)),
    }


if __name__ == "__main__":
    
    import sys

    if len(sys.argv) != 2:
        print("Usage: uv run predict.py payload.json")
        sys.exit(1)

    arg = sys.argv[1]
    p = Path(arg)
    if p.exists():
        payload = json.loads(p.read_text())
    else:
        payload = json.loads(arg)

    out = predict(payload)
    print(json.dumps(out, indent=2))
