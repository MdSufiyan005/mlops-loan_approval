import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from prometheus_fastapi_instrumentator import Instrumentator


class PredictionRequest(BaseModel):
    features: dict[str, Any] = Field(..., description="Feature map keyed by training column names")


app = FastAPI(title="Loan Approval Backend", version="0.1.0")

# Instrument the FastAPI app for Prometheus
Instrumentator().instrument(app).expose(app)


@lru_cache(maxsize=1)
def load_assets():
    model_path = Path(os.getenv("MODEL_PATH", "artifacts/model.joblib"))
    preprocessor_path = Path(os.getenv("PREPROCESSOR_PATH", "artifacts/preprocessor.joblib"))
    metadata_path = Path(os.getenv("METADATA_PATH", "artifacts/metadata.json"))

    if not model_path.exists() or not preprocessor_path.exists() or not metadata_path.exists():
        raise FileNotFoundError("Model artifacts not found. Run training first to create ./artifacts.")

    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return model, preprocessor, metadata


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/schema")
def schema():
    _, _, metadata = load_assets()
    return metadata


@app.post("/predict")
def predict(payload: PredictionRequest):
    model, preprocessor, metadata = load_assets()
    feature_cols = metadata["feature_columns"]

    missing = [c for c in feature_cols if c not in payload.features]
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing features: {missing}")

    row = {k: payload.features[k] for k in feature_cols}
    X = pd.DataFrame([row])
    transformed = preprocessor.transform(X)
    transformed_dense = transformed.toarray() if hasattr(transformed, "toarray") else transformed

    pred = int(model.predict(transformed_dense)[0])
    prob = float(model.predict_proba(transformed_dense)[0, 1])

    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(transformed_dense)
        if isinstance(shap_values, list):
            values = np.array(shap_values[1][0]).flatten()
        else:
            values = np.array(shap_values[0]).flatten()
    except Exception:
        # Fallback for non-tree models like LogisticRegression
        if hasattr(model, "coef_"):
            # Use coefficients multiplied by feature values as a proxy for feature importance
            values = (model.coef_[0] * transformed_dense[0]).flatten()
        else:
            values = np.zeros(transformed_dense.shape[1])

    top_idx = np.argsort(np.abs(values))[-5:][::-1]
    explanation = [
        {"feature_index": int(i), "shap_value": float(values[i])}
        for i in top_idx
    ]

    return {
        "prediction": pred,
        "approval_probability": prob,
        "decision": "approved" if pred == 1 else "rejected",
        "top_shap_contributors": explanation,
    }
