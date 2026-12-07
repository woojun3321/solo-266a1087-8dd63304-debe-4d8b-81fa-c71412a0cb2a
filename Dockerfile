FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY data ./data

ENV DATASET_PATH=/app/data/samples.jsonl \
    BATCH_SIZE=8 \
    PREFETCH_DEPTH=2 \
    READ_DELAY_MS=1000

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
