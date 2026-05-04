FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y libgomp1 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --default-timeout=100 --no-cache-dir -r /app/requirements.txt

COPY ml /app/ml
COPY data /app/data
COPY artifacts /app/artifacts

CMD ["python", "ml/train.py"]
