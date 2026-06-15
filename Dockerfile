FROM python:3.11-slim

WORKDIR /app

ENV CUDA_VISIBLE_DEVICES=-1

ENV INPUT_DIR=/app/input \
    OUTPUT_DIR=/app/output \
    MODEL_PATH=/app/models/my_catboost.cbm

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["python", "app/main.py"]
