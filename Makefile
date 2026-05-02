PYTHON ?= python3

.PHONY: install data train train-mlflow backend frontend compose-up compose-down

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

data:
	$(PYTHON) ml/download_data.py

train:
	$(PYTHON) ml/train.py

train-mlflow:
	MLFLOW_TRACKING_URI=http://localhost:5000 $(PYTHON) ml/train.py

backend:
	uvicorn backend.app.main:app --host 0.0.0.0 --port 8000

frontend:
	streamlit run frontend/app.py --server.port 8501 --server.address 0.0.0.0

compose-up:
	docker compose up --build

compose-down:
	docker compose down
