# White-paper research agent — single container, no system packages needed
# (pdfplumber renders pages with pypdfium2, which ships its own binary wheel).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app/ app/
COPY detector/__init__.py detector/pages.py detector/
COPY models/ models/
COPY static/ static/
COPY documents/ documents/

# Build the text index at image build time (no API key needed). Figure readings and
# embeddings need the key, so they are created on first start and kept in /app/.cache.
RUN python -c "from app.config import get_settings; from app.ingest import load_corpus; load_corpus(get_settings())"

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health')"
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
