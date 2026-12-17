FROM python:3.11-slim

# libgl1 + libglib2.0-0: needed by OpenCV, which the OCR package (RapidOCR) uses
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only torch: much smaller image than the default CUDA build
RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# HF_HOME=/models -> the embedding model is saved in a Docker volume (downloaded once)
ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    HF_HOME=/models

EXPOSE 8000 8501

# run_docker.sh decides what to start: "api" (default) or "ui"
ENTRYPOINT ["sh", "/app/run_docker.sh"]
CMD ["api"]
