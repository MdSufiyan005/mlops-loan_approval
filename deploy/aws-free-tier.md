# AWS Free-Tier Deployment (MVP)

This project is designed for an EC2-based free-tier deployment.

## 1) Create EC2
- Instance: `t2.micro` (free tier eligible)
- OS: Ubuntu 22.04
- Storage: 8-16 GB
- Open inbound ports: `22`, `8000`, `8501`, `5000` (optional for MLflow UI)

## 2) Install Docker on EC2
```bash
sudo apt update
sudo apt install -y docker.io docker-compose-v2 git
sudo usermod -aG docker $USER
newgrp docker
```

## 3) Clone and bootstrap
```bash
git clone <your-repo-url>
cd mlops_pba
cp .env.example .env
```

## 4) Download dataset and train model once
For Kaggle auth, create `/home/ubuntu/.kaggle/kaggle.json`.

```bash
python3 -m pip install -r requirements.txt
python3 ml/download_data.py
python3 ml/train.py
```

## 5) Run stack
```bash
docker compose -f docker-compose.prod.yml up -d --build
```

Access:
- Frontend: `http://<EC2_PUBLIC_IP>:8501`
- Backend: `http://<EC2_PUBLIC_IP>:8000/docs`
- MLflow: `http://<EC2_PUBLIC_IP>:5000`

## 6) Optional: add Nginx + domain
Use Nginx reverse proxy and free TLS from Let's Encrypt once MVP is stable.
