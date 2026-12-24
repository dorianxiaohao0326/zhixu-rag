FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    RAG_DATA_DIR=/app/data \
    RAG_MODEL_DIR=/app/models/bge-small-zh-v1.5 \
    RAG_COOKIE_PATH=/ \
    PYTHONPATH=/app/backend

WORKDIR /app

COPY backend/requirements.txt /app/backend/requirements.txt
RUN python -m pip install --upgrade pip \
    && python -m pip install -r /app/backend/requirements.txt

COPY scripts/download_model.py /app/scripts/download_model.py
RUN python /app/scripts/download_model.py --output /app/models/bge-small-zh-v1.5

COPY index.html styles.css app.js /app/
COPY backend/app /app/backend/app

RUN groupadd --system zhixu \
    && useradd --system --gid zhixu --home-dir /app --shell /usr/sbin/nologin zhixu \
    && mkdir -p /app/data \
    && chown -R zhixu:zhixu /app

USER zhixu
EXPOSE 8000
VOLUME ["/app/data"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=3)" || exit 1

CMD ["python", "-m", "uvicorn", "app.main:app", "--app-dir", "backend", "--host", "0.0.0.0", "--port", "8000"]
