# Serving image (API or UI). The index is NOT baked in: mount it at /app/index (see docker-compose.yml).
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface SENTENCE_TRANSFORMERS_HOME=/app/.cache/sentence_transformers
WORKDIR /app
COPY requirements-serve.txt ./
# CPU-only torch keeps the image ~1.5 GB smaller than the default CUDA build
# Two separate steps: if the second fails on a slow connection, the big torch download is kept (cached layer).
# Long timeout + retries for slow networks.
RUN pip install --default-timeout=300 --retries 10 --extra-index-url https://download.pytorch.org/whl/cpu torch
RUN pip install --default-timeout=300 --retries 10 -r requirements-serve.txt
COPY reviewqa ./reviewqa
COPY config ./config
COPY streamlit_app.py ./
COPY data/question_eval.jsonl ./data/question_eval.jsonl
RUN useradd -m app && mkdir -p /app/index /app/.cache /app/state && chown -R app /app
USER app
EXPOSE 8000 8501
HEALTHCHECK --interval=15s --timeout=3s --start-period=300s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status==200 else 1)"
CMD ["python", "-m", "reviewqa", "serve", "--index", "/app/index/index.pkl", "--host", "0.0.0.0", "--port", "8000"]
