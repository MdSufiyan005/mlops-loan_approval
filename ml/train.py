import json
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "loan_approval_dataset.csv"
ARTIFACT_DIR = ROOT / "artifacts"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


def resolve_target_column(df: pd.DataFrame) -> str:
    candidates = ["loan_status", "Loan_Status", "loan_approved", "target"]
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(f"Could not find target column in dataset. Columns: {list(df.columns)}")


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    if "loan_status" in df.columns:
        df["loan_status"] = (
            df["loan_status"]
            .astype(str)
            .str.strip()
            .str.lower()
            .map({"approved": 1, "rejected": 0, "yes": 1, "no": 0})
            .fillna(df["loan_status"])
        )
    return df


def build_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    num_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    
    cat_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer(
        transformers=[
            ("num", num_pipeline, numeric),
            ("cat", cat_pipeline, categorical),
        ]
    )


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Download from Kaggle and place CSV there."
        )

    df = pd.read_csv(DATA_PATH)
    df = clean_columns(df)
    target_col = resolve_target_column(df)
    y = pd.to_numeric(df[target_col], errors="coerce")
    if y.isnull().any():
        y = (
            df[target_col]
            .astype(str)
            .str.strip()
            .str.lower()
            .map({"approved": 1, "rejected": 0, "yes": 1, "no": 0})
        )
    if y.isnull().any():
        raise ValueError("Unable to convert target column to binary labels.")
    y = y.astype(int)

    X = df.drop(columns=[target_col])
    X.columns = [c.strip().lower().replace(" ", "_") for c in X.columns]

    if "loan_id" in X.columns:
        X = X.drop(columns=["loan_id"])

    categorical = X.select_dtypes(include=["object"]).columns.tolist()
    numeric = [c for c in X.columns if c not in categorical]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", f"file://{ROOT / 'mlruns'}")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("loan-approval-mvp")

    candidate_models = {
        "RandomForest": RandomForestClassifier(
            n_estimators=300, max_depth=12, random_state=42
        ),
        "Logistic": LogisticRegression(random_state=42, max_iter=1000),
        "XGBoost": XGBClassifier(random_state=42),
        "LightGBM": LGBMClassifier(random_state=42, verbose=-1),
    }

    best_accuracy = -1.0
    best_results = {}
    comparison_rows = []

    for model_name, model in candidate_models.items():
        preprocessor = build_preprocessor(numeric=numeric, categorical=categorical)
        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])

        with mlflow.start_run(run_name=model_name):
            pipeline.fit(X_train, y_train)
            preds = pipeline.predict(X_test)
            probs = pipeline.predict_proba(X_test)[:, 1]

            metrics = {
                "accuracy": float(accuracy_score(y_test, preds)),
                "precision": float(precision_score(y_test, preds)),
                "recall": float(recall_score(y_test, preds)),
                "f1": float(f1_score(y_test, preds)),
                "roc_auc": float(roc_auc_score(y_test, probs)),
            }
            print(f"model : {model_name}")
            print(f"metrics : {metrics}")
            mlflow.log_param("model", model_name)
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(pipeline, artifact_path="model")

            comparison_rows.append({"model_name": model_name, **metrics})
            if metrics["accuracy"] > best_accuracy:
                best_accuracy = metrics["accuracy"]
                best_results = {
                    "model_name": model_name,
                    "metrics": metrics,
                    "model": pipeline.named_steps["model"],
                    "preprocessor": pipeline.named_steps["preprocessor"],
                }

    if not best_results:
        raise RuntimeError("No model runs were executed.")

    comparison_df = pd.DataFrame(comparison_rows).sort_values(
        by=["accuracy", "f1", "roc_auc"], ascending=False
    )
    comparison_df.to_csv(ARTIFACT_DIR / "model_comparison.csv", index=False)

    selected_model = best_results["model"]
    selected_preprocessor = best_results["preprocessor"]
    if hasattr(selected_model, "feature_importances_"):
        np.save(ARTIFACT_DIR / "feature_importances.npy", selected_model.feature_importances_)

    joblib.dump(selected_model, ARTIFACT_DIR / "model.joblib")
    joblib.dump(selected_preprocessor, ARTIFACT_DIR / "preprocessor.joblib")

    metadata = {
        "selected_model_name": best_results["model_name"],
        "selected_model_metrics": best_results["metrics"],
        "feature_columns": X.columns.tolist(),
        "categorical_features": categorical,
        "numeric_features": numeric,
        "target_column": target_col,
    }
    (ARTIFACT_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(
        "Training complete. Selected model:",
        best_results["model_name"],
        "| accuracy:",
        f"{best_results['metrics']['accuracy']:.4f}",
    )


if __name__ == "__main__":
    main()
