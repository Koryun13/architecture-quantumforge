FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf

WORKDIR /app
# CPU build of torch is much smaller than CUDA; only the LLM (Ollama container) needs a GPU
RUN pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

# Download the embedding model at build time so the bot needs no internet at runtime
ARG EMBEDDING_MODEL=intfloat/multilingual-e5-base
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('${EMBEDDING_MODEL}')"
ENV HF_HUB_OFFLINE=1

COPY rag_bot/ rag_bot/
COPY knowledge_base/ knowledge_base/
COPY data/malicious/ data/malicious/
COPY index/ index/

EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "rag_bot.api:app", "--host", "0.0.0.0", "--port", "8000"]
