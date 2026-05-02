# Loan Approval MLOps MVP

End-to-end MVP pipeline for a loan approval system using:
- Docker (model lifecycle, backend, frontend)
- GitHub Actions (CI for dependency checks and image build)
- MLflow (experiment tracking + model logging)
- SHAP (prediction explainability)
- AWS free-tier deployment path (EC2)

Dataset: [Kaggle Loan Approval Prediction](https://www.kaggle.com/datasets/architsharma01/loan-approval-prediction-dataset)

## Architecture
- `ml/download_data.py`: pulls dataset from Kaggle.
- `ml/train.py`: multi-model preprocessing/training, MLflow comparison logging, best-model artifact export.
- `backend/app/main.py`: FastAPI inference API with SHAP explanations.
- `frontend/app.py`: Streamlit UI for interactive predictions.
- `docker-compose.yml`: MLflow + backend + frontend stack.
- `.github/workflows/ci.yml`: CI checks and Docker build smoke.
- `deploy/aws-free-tier.md`: deployment guide.

## Quick Start (Local)

### 1) Install deps
```bash
python3 -m pip install -r requirements.txt
```

### 2) Download data
Set up Kaggle credentials first (`~/.kaggle/kaggle.json`) then:
```bash
python3 ml/download_data.py
```

### 3) Train and generate artifacts
```bash
python3 ml/train.py
```
This writes:
- `artifacts/model.joblib`
- `artifacts/preprocessor.joblib`
- `artifacts/metadata.json`
- `artifacts/model_comparison.csv`

Training now evaluates multiple models (`RandomForestClassifier`, `ExtraTreesClassifier`, `GradientBoostingClassifier`) and automatically selects the best one by test accuracy for inference artifacts.

To log runs into the dashboard at `http://localhost:5000`, run training with MLflow server URI:
```bash
make train-mlflow
```

### 4) Run with Docker Compose
```bash
docker compose up --build
```

If you want training to happen through Docker and still log to the same MLflow UI:
```bash
docker compose run --rm trainer
```

Services:
- Frontend: `http://localhost:8501`
- Backend docs: `http://localhost:8000/docs`
- MLflow UI: `http://localhost:5000`

## API Example
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": {
      "no_of_dependents": 2,
      "education": "Graduate",
      "self_employed": "No",
      "income_annum": 5000000,
      "loan_amount": 12000000,
      "loan_term": 12,
      "cibil_score": 780,
      "residential_assets_value": 4000000,
      "commercial_assets_value": 3000000,
      "luxury_assets_value": 10000000,
      "bank_asset_value": 4500000
    }
  }'
```

## Notes
- This is an MVP by design (not production-hardened).
- SHAP output in API currently returns top contributing transformed feature indexes.
- For production, add model registry approvals, data validation, auth, monitoring alarms, and cost controls.
- In MLflow UI, check experiment `loan-approval-mvp` (not only `Default`) and clear any stale search filters if runs do not show.
- MLflow is configured with `--serve-artifacts`, so host training (`make train-mlflow`) can log model artifacts without needing write access to container paths.
